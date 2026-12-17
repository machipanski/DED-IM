from __future__ import annotations
from typing import TYPE_CHECKING
from components.bottleneck import Bridge, BridgeRegions
from components.offset import Loop, OffsetRegions, Offset
from components.thin_walls import ThinWallRegions, ThinWall
from components.large_areas import Sub_island, ZigZag, ZigZagRegions
from components.layer import Layer, Island
from components.path_tools import Path
from cv2 import imread, imwrite, line, LINE_8
from dataclasses import dataclass
from PIL import Image, ImageDraw
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import os
import shutil
import subprocess
import datetime
import h5py
import yaml
# import ezdxf
from ezdxf import path as ezdxf_path
from ezdxf import units as ezdxf_units
from ezdxf import readfile as ezdxf_readfile
from ezdxf import new as ezdxf_new
import re

if TYPE_CHECKING:
    from typing import List


class System_Paths:
    """Maintains the organization of paths within the program's folder to avoid loading unprocessed items."""

    def __init__(self, home: str):
        """Initializes the System_Paths object with the home directory."""
        self.home = home
        self.input = self.home + "/input"
        self.output_root = self.home + "/output"
        self.output = self.output_root
        self.slicer = self.home + "/slicing-with-images"
        self.sliced = self.home + "/input/sliced"
        self.layers: List[Layer] = []
        self.selected = ""
        self.save_file_name = ""
        self.project_output = self.output_root

    def save_path_as_gif(
        self, points, steps, frame_size, output_path="last_drawing_animation.gif"
    ):
        """
        Creates a GIF animation showing the progressive drawing of a sequence of points.

        :param points: List of (y, x) tuples representing the sequence of points to draw.
        :param steps: Number of points (segments) to add per frame.
        :param frame_size: Tuple (height, width) for the image size.
        :param output_path: Path to save the GIF file.
        """
        os.chdir(self.output)
        frames = []
        img = Image.new(
            "L", (frame_size[1], frame_size[0]), 0
        )  # Grayscale image, (width, height)
        draw = ImageDraw.Draw(img)

        for i in range(0, len(points) - 1, steps):
            end = min(i + steps, len(points) - 1)
            for j in range(i, end):
                y1, x1 = points[j]
                y2, x2 = points[j + 1]
                draw.line([x1, y1, x2, y2], fill=255, width=1)
            frames.append(img.copy())

        if frames:
            print(f"Saving GIF with {len(frames)} frames to {output_path}...")
            frames[0].save(
                output_path,
                save_all=True,
                append_images=frames[1:],
                duration=500,
                loop=0,
            )
        os.chdir(self.home)

    def _normalize_source_name(self, source_file_path: str) -> str:
        source_name = os.path.basename(source_file_path)
        source_name = os.path.splitext(source_name)[0]
        return source_name.replace(" ", "_")

    def create_project(self, source_file_path: str) -> str:
        """Create a new project output folder using source file name + timestamp."""
        source_name = self._normalize_source_name(source_file_path)
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        project_name = f"{source_name}_{timestamp}"
        project_path = os.path.join(self.output_root, project_name)
        os.makedirs(project_path, exist_ok=True)
        self.project_output = project_path
        self.output = project_path
        return project_path

    def _copy_hdf5_to_project(self, save_file_name: str) -> str | None:
        project_path = os.path.join(self.output, save_file_name)
        root_path = os.path.join(self.output_root, save_file_name)
        if os.path.exists(root_path) and root_path != project_path:
            shutil.copy2(root_path, project_path)
            return project_path
        if os.path.exists(project_path):
            return project_path
        return None

    def create_hdf5_file(self, name: str) -> str:
        """Creates a new HDF5 file with the given name in the current project output directory."""
        if self.output == self.output_root:
            self.create_project(name)
        save_path = os.path.join(self.output, f"{name}.hdf5")
        os.makedirs(self.output, exist_ok=True)
        save_file = h5py.File(save_path, "a")
        save_file_name = save_file.name
        save_file.close()
        self.save_file_name = f"{name}.hdf5"
        return save_file_name

    def create_new_hdf5_group(self, path: str) -> str:
        """Creates a new HDF5 group with the given path in the current HDF5 file."""
        os.chdir(self.output)
        f = h5py.File(self.save_file_name, "a")
        if not (f.get(path)):
            group = f.create_group(path)
            group_name = group.name
        else:
            group_name = f.get(path).name
        f.close()
        os.chdir(self.home)
        return group_name

    def load_hdf5_file(self, save_file_name: str) -> h5py.File:
        """Loads the HDF5 file with the given name and updates the project output folder."""
        project_file_path = os.path.join(self.output, save_file_name)
        if not os.path.exists(project_file_path):
            root_file_path = os.path.join(self.output_root, save_file_name)
            if os.path.exists(root_file_path):
                shutil.copy2(root_file_path, project_file_path)
        save_file = h5py.File(project_file_path, "a")
        self.save_file_name = save_file_name
        return save_file

    def rename_hdf5_file(self, file_path: str, new_name: str) -> str:
        """Renames an HDF5 file and updates string attributes containing its old name."""
        file_path = os.path.abspath(file_path)
        old_filename = os.path.basename(file_path)
        extension = os.path.splitext(old_filename)[1]
        old_name = os.path.splitext(old_filename)[0]
        new_name = os.path.basename(new_name.strip())
        if new_name.lower().endswith(extension.lower()):
            new_name = new_name[: -len(extension)]
        if not new_name or new_name in {".", ".."}:
            raise ValueError("The new HDF5 file name cannot be empty.")

        new_path = os.path.join(os.path.dirname(file_path), new_name + extension)
        if new_path != file_path and os.path.exists(new_path):
            raise FileExistsError(f"An HDF5 file named '{new_name + extension}' already exists.")

        def replace_name(value):
            if isinstance(value, (bytes, np.bytes_)):
                return bytes(value).replace(old_name.encode(), new_name.encode())
            if isinstance(value, str):
                return value.replace(old_name, new_name)
            if isinstance(value, np.ndarray) and value.dtype.kind in "SUO":
                flat_values = value.reshape(-1).tolist()
                if not all(isinstance(item, (str, bytes, np.bytes_)) for item in flat_values):
                    return value
                replaced = [replace_name(item) for item in flat_values]
                if value.dtype.kind == "S":
                    width = max((len(item) for item in replaced), default=1)
                    return np.asarray(replaced, dtype=f"S{width}").reshape(value.shape)
                if value.dtype.kind == "U":
                    return np.asarray(replaced, dtype=str).reshape(value.shape)
                return np.asarray(replaced, dtype=h5py.string_dtype("utf-8")).reshape(value.shape)
            return value

        with h5py.File(file_path, "r+") as save_file:
            objects = [save_file]
            save_file.visititems(lambda _name, obj: objects.append(obj))
            for obj in objects:
                for key in list(obj.attrs):
                    original = obj.attrs[key]
                    renamed = replace_name(original)
                    if isinstance(original, (str, bytes, np.bytes_)) or (
                        isinstance(original, np.ndarray)
                        and original.dtype.kind in "SUO"
                    ):
                        if not np.array_equal(original, renamed):
                            del obj.attrs[key]
                            obj.attrs[key] = renamed

        os.rename(file_path, new_path)
        self.output = os.path.dirname(new_path)
        self.project_output = self.output
        self.save_file_name = os.path.basename(new_path)
        self.selected = new_name
        return new_path

    def list(self, origins=0, layers=0, isles=0):
        """Lists files in the specified directories."""
        list = []
        if origins == 1:
            os.chdir(self.sliced)
            list = sorted([x for x in os.listdir() if x.endswith(".pgm")])
        if layers == 1:
            os.chdir(self.output)
            list = sorted([x for x in os.listdir() if x.endswith(".json")])
        if isles == 1:
            os.chdir(self.output)
            list = sorted([x for x in os.listdir() if x.endswith("I", 5)])
        os.chdir(self.home)
        return list

    def load_bridges_hdf5(self, layer_name: str, island: Island) -> None:
        """Loads bridge data from the HDF5 file for the given layer and island."""
        os.chdir(self.output)
        f = h5py.File(self.save_file_name, "r")
        bridges_group = f.get(f"/{layer_name}/{island.name}/bridges")
        if bridges_group:
            island.bridges = BridgeRegions()
            island.bridges.offset_bridges = []
            island.bridges.zigzag_bridges = []
            island.bridges.cross_over_bridges = []
            for i_key, i_item in bridges_group.items():
                if isinstance(i_item, h5py.Group):
                    if i_key == "cross_over_bridges":
                        b_group = bridges_group.get(i_key)
                        cob = island.bridges.cross_over_bridges
                    if i_key == "zigzag_bridges":
                        b_group = bridges_group.get(i_key)
                        cob = island.bridges.zigzag_bridges
                    if i_key == "offset_bridges":
                        b_group = bridges_group.get(i_key)
                        cob = island.bridges.offset_bridges
                    for j_key, j_item in b_group.items():
                        b_region_group = b_group.get(j_key)
                        b_region_group_props = dict(b_region_group.attrs)
                        cob.append(
                            Bridge(
                                j_key, [], [], [], 0, [], [], [], **b_region_group_props
                            )
                        )
                        for k_key, k_item in b_region_group.items():
                            setattr(cob[-1], k_key, np.array(k_item))
        f.close()
        os.chdir(self.home)
        return

    def save_img(self, img, name, cmap=None, **kwargs):
        os.chdir(self.output)
        plt.imsave(name, img, cmap=cmap, **kwargs)
        os.chdir(self.home)
        pass

    def load_graph_hdf5(self, path: str, name: str) -> np.array:
        """Loads a graph from the HDF5 file."""
        os.chdir(self.output)
        f = h5py.File(self.save_file_name, "r")
        try:
            local = f.get(path)
            adj_matrix = local[name][:]
        except:
            adj_matrix = []
        finally:
            f.close()
            os.chdir(self.home)
            G_loaded = nx.from_numpy_array(adj_matrix)
        return G_loaded

    def load_img_hdf5(self, path: str, name: str) -> np.array:
        os.chdir(self.output)
        f = h5py.File(self.save_file_name, "r")
        try:
            local = f.get(path)
            if local is None or name not in local:
                img = np.array([])
            else:
                img = np.array(local[name])
        except Exception:
            img = np.array([])
        finally:
            f.close()
            os.chdir(self.home)
        return img

    def load_img(self, path: str) -> np.array:
        f = h5py.File(path, "r")
        try:
            local = f.get(path)
            if local is None or name not in local:
                img = np.array([])
            else:
                img = np.array(local[name])
        except Exception:
            img = np.array([])
        finally:
            f.close()
            os.chdir(self.home)
        return img

    def load_islands_hdf5(self, layer: Layer) -> None:
        os.chdir(self.output)
        f = h5py.File(self.save_file_name, "r")
        if hasattr(layer, "name"):
            layer_group = f.get(layer.name)
            layer.islands = []
            for l_key, l_item in layer_group.items():
                if isinstance(l_item, h5py.Group):
                    if l_key == "layer_final_path":
                        # if not hasattr(layer, "layer_final_path"):
                        if not hasattr(layer.layer_final_path, "sequence"):
                            layer.layer_final_path = Path("layer_final_path", [])
                        for name_atributo, valor_atributo in layer_group[
                            l_key
                        ].attrs.items():
                            setattr(
                                layer.layer_final_path, name_atributo, valor_atributo
                            )
                    else:
                        island_group = layer_group.get(l_key)
                        layer.islands.append(Island(**island_group.attrs))
                        for i_key, i_item in island_group.items():
                            if isinstance(i_item, h5py.Dataset):
                                setattr(layer.islands[-1], i_key, np.array(i_item))
        f.close()
        os.chdir(self.home)
        return

    def load_island_paths_hdf5(self, layer_name: str, island: Island) -> None:
        os.chdir(self.output)
        f = h5py.File(self.save_file_name, "r")
        island_group = f.get(f"/{layer_name}/{island.name}")
        etr_group = island_group.get("external_tree_route")
        itr_group = island_group.get("internal_tree_route")
        twtr_group = island_group.get("thinwalls_tree_route")
        isltr_group = island_group.get("island_route")
        if etr_group:
            island.external_tree_route = Path(
                "external_tree_route",
                list(etr_group.get("sequence")),
                jumps=list(etr_group.get("jumps")),
                img=self.load_img_hdf5(
                    f"/{layer_name}/{island.name}/external_tree_route", "img"
                ),
            )
        if itr_group:
            island.internal_tree_route = []
            if "sequence" in itr_group:
                sequence = itr_group["sequence"][()].tolist()
                jumps = itr_group["jumps"][()].tolist() if "jumps" in itr_group else []
                island.internal_tree_route.append(
                    Path(
                        itr_group.attrs.get("name", "internal_tree_route"),
                        sequence,
                        jumps=jumps,
                        img=self.load_img_hdf5(
                            f"/{layer_name}/{island.name}/internal_tree_route", "img"
                        ),
                    )
                )
            else:
                internal_routes = {}
                for dataset_name in itr_group:
                    if dataset_name.endswith("_sequence"):
                        route_name = dataset_name[: -len("_sequence")]
                        values = itr_group.get(dataset_name)[()]
                        internal_routes.setdefault(route_name, {})["sequence"] = (
                            values.tolist()
                            if hasattr(values, "tolist")
                            else list(values)
                        )
                    elif dataset_name.endswith("_jumps"):
                        route_name = dataset_name[: -len("_jumps")]
                        values = itr_group.get(dataset_name)[()]
                        internal_routes.setdefault(route_name, {})["jumps"] = (
                            values.tolist()
                            if hasattr(values, "tolist")
                            else list(values)
                        )
                for route_name in sorted(internal_routes):
                    route_data = internal_routes[route_name]
                    island.internal_tree_route.append(
                        Path(
                            route_name,
                            route_data.get("sequence", []),
                            jumps=route_data.get("jumps", []),
                        )
                    )
        if twtr_group:
            island.thinwalls_tree_route = Path(
                "thinwalls_tree_route",
                list(twtr_group.get("sequence")),
                jumps=list(twtr_group.get("jumps")),
                img=self.load_img_hdf5(
                    f"/{layer_name}/{island.name}/thinwalls_tree_route", "img"
                ),
            )
            # island.thinwalls_tree_route.img = list(twtr_group.get("img"))
        if isltr_group:
            island.island_route = Path(
                "island_route",
                list(isltr_group.get("sequence")),
                jumps=list(isltr_group.get("jumps")),
                img=self.load_img_hdf5(
                    f"/{layer_name}/{island.name}/island_route", "img"
                ),
            )
        f.close()
        os.chdir(self.home)
        return

    def load_layers_hdf5(self) -> List[Layer]:
        os.chdir(self.output)
        f = h5py.File(self.save_file_name, "r")
        layers = []
        for key, item in f.items():
            if key == "folders_structure":
                for name_atributo, valor_atributo in f[key].attrs.items():
                    setattr(self, name_atributo, valor_atributo)
            else:
                layers.append(Layer(**dict(f[key].attrs)))
                layers[-1].original_img = np.array(f.get(f"/{key}/original_img"))
                layers[-1].prohibited_areas = np.array(
                    f.get(f"/{key}/prohibited_areas")
                )
        f.close()
        os.chdir(self.home)
        return layers

    def load_offsets_hdf5(self, layer_name, island: Island) -> None:
        os.chdir(self.output)
        f = h5py.File(self.save_file_name, "r")
        group = f.get(f"/{layer_name}/{island.name}/offsets")
        island.offsets = OffsetRegions()
        try:
            island.offsets.all_valid_loops = np.array(group["all_loops"])
            for region_name in list(group.keys()):
                if region_name.startswith("Reg"):
                    island.offsets.regions.append(
                        Offset(region_name, np.array(group[region_name + "/img"]), [])
                    )
                    region_group = group.get(region_name)
                    for i_key, i_item in region_group.items():
                        if isinstance(i_item, h5py.Group):
                            loops_group = region_group.get(i_key)
                            for loop_name in list(loops_group.keys()):
                                island.offsets.regions[-1].loops.append(
                                    Loop(
                                        loops_group[loop_name].attrs["name"],
                                        np.array(loops_group[loop_name]),
                                        loops_group[loop_name].attrs["offset_level"],
                                        [],
                                        **loops_group[loop_name].attrs,
                                    )
                                )
                        elif isinstance(i_item, h5py.Dataset):
                            setattr(island.offsets.regions[-1], i_key, np.array(i_item))
        except:
            pass
        finally:
            f.close()
            os.chdir(self.home)
        return

    def load_thin_walls_hdf5(self, layer_name: str, island: Island) -> None:
        os.chdir(self.output)
        f = h5py.File(self.save_file_name, "r")
        island_group = f.get(f"/{layer_name}/{island.name}")
        twr_group = island_group.get("thin_walls")
        if twr_group:
            island.thin_walls = ThinWallRegions()
            island.thin_walls.regions = []
            for i_key, i_item in twr_group.items():
                if isinstance(i_item, h5py.Group):
                    tw_group = twr_group.get(i_key)
                    island.thin_walls.regions.append(ThinWall(**tw_group.attrs))
                    setattr(island.thin_walls.regions[-1], "name", i_key)
                    for i_key, i_item in tw_group.items():
                        setattr(island.thin_walls.regions[-1], i_key, np.array(i_item))
                if isinstance(i_item, h5py.Dataset):
                    setattr(island.thin_walls, i_key, np.array(i_item))
        f.close()
        os.chdir(self.home)
        return

    def load_bulky_hdf5(self, layer_name: str, island: Island) -> None:
        os.chdir(self.output)
        f = h5py.File(self.save_file_name, "r")
        island_group = f.get(f"/{layer_name}/{island.name}")
        if island_group is not None:
            zzr_group = island_group.get("zigzags")
            if zzr_group:
                island.zigzags = ZigZagRegions()
                int_isl = island.zigzags.internal_islands
                int_isl_group = zzr_group.get("internal_islands")
                if int_isl_group is not None:
                    for i_key, i_item in int_isl_group.items():
                        region_group = int_isl_group.get(i_key)
                        if region_group is None:
                            continue
                        thisimage = (
                            np.array(region_group.get("img"))
                            if region_group.get("img") is not None
                            else np.array([])
                        )
                        thislarge_areas = (
                            np.array(region_group.get("large_areas"))
                            if region_group.get("large_areas") is not None
                            else np.array([])
                        )
                        # int_isl.append(
                        #     Sub_island(i_key, thisimage, large_areas=thislarge_areas)
                        # )
                        int_isl.append(
                            Sub_island(
                                i_key,
                                thisimage,
                                large_areas=thislarge_areas,
                            )
                        )
                        intisl = int_isl[-1]
                        for attr_name, attr_value in region_group.attrs.items():
                            if attr_name not in {"name"}:
                                setattr(intisl, attr_name, attr_value)
                        for j_key, j_item in region_group.items():
                            if isinstance(j_item, h5py.Group):
                                if j_key.startswith("l_regions"):
                                    l_region_group = region_group.get(j_key)
                                    for l_key, l_item in l_region_group.items():
                                        setattr(
                                            int_isl[-1],
                                            "l_regions",
                                            int_isl[-1].l_regions
                                            + [
                                                ZigZag(
                                                    l_key,
                                                    [],
                                                    **dict(l_region_group.attrs),
                                                )
                                            ],
                                        )
                                        for k_key, k_item in l_region_group.get(
                                            l_key
                                        ).items():
                                            setattr(
                                                int_isl[-1].l_regions[-1],
                                                k_key,
                                                np.array(k_item),
                                            )
                                if j_key.startswith("w_regions"):
                                    w_region_group = region_group.get(j_key)
                                    for w_key, w_item in w_region_group.items():
                                        setattr(
                                            int_isl[-1],
                                            "w_regions",
                                            int_isl[-1].w_regions
                                            + [
                                                ZigZag(
                                                    w_key,
                                                    [],
                                                    **dict(w_region_group.attrs),
                                                )
                                            ],
                                        )
                                        for k_key, k_item in w_region_group.get(
                                            w_key
                                        ).items():
                                            setattr(
                                                int_isl[-1].w_regions[-1],
                                                k_key,
                                                np.array(k_item),
                                            )
        f.close()
        os.chdir(self.home)
        return

    def save_layers(self, save_name, layers_list: List[Layer]):
        os.chdir(self.output)
        try:
            f = h5py.File(save_name + ".hdf5", "r")
        except:
            last_part = save_name.rsplit("/", 1)[-1]
            self.create_hdf5_file(last_part)
            # f = h5py.File(save_name, "a")
        for layer in layers_list:
            self.create_new_hdf5_group(layer.name)
            self.save_props_hdf5(layer.name, layer.__dict__)
            self.save_img_hdf5(layer.name, "original_img", layer.original_img)
            for island in layer.islands:
                self.create_new_hdf5_group(f"{layer.name}/{island.name}")
                self.save_props_hdf5(f"{layer.name}/{island.name}", island.__dict__)
                self.save_img_hdf5(f"{layer.name}/{island.name}", "img", island.img)
        os.chdir(self.home)
        return

    def save_folders_structure(self, hdf5_file_name):
        os.chdir(self.output)
        f = h5py.File(hdf5_file_name + ".hdf5", "a")
        self.create_new_hdf5_group("folders_structure")
        self.selected = hdf5_file_name
        self.save_props_hdf5("/folders_structure", self.__dict__)
        f.close()
        os.chdir(self.home)
        return

    def save_graph_hdf5(self, path, name, G):
        os.chdir(self.output)
        f = h5py.File(self.save_file_name, "a")
        adj_matrix = nx.to_numpy_array(G)
        try:
            local = f.get(path)
            if local.get(name):
                self.delete_item_hdf5(path + "/" + name)
                # local[name][...] = adj_matrix
            # else:
            local.create_dataset(name, data=adj_matrix)
        except:
            print("   ERROR: didn´t saved the graph")
            pass
        finally:
            f.close()
            os.chdir(self.home)
        return

    def save_props_hdf5(self, path, dict, **kwargs) -> None:
        os.chdir(self.output)
        f = h5py.File(self.save_file_name, "a")
        local = f.get(path)
        if kwargs:
            for key, value in kwargs.items():
                if isinstance(value, object):
                    pass
                    # if value.dtype == "O":
                    #     pass
                if len(np.array(value).tobytes()) <= 64 * 1024:
                    try:
                        local.attrs[key] = value
                    except:
                        pass
        else:
            for key, value in dict.items():
                try:
                    if len(np.array(value).tobytes()) <= 64 * 1024:
                        local.attrs[key] = value
                except:
                    if isinstance(value, str):
                        newvalue = [
                            item if item else [999999, 999999] for item in value
                        ]
                        local.attrs[key] = newvalue
        f.close()
        os.chdir(self.home)
        return

    def save_seq_hdf5(self, path, name, seq):
        os.chdir(self.output)
        f = h5py.File(self.save_file_name, "a")
        try:
            local = f.get(path)
            if local.get(name):
                self.delete_item_hdf5(path + "/" + name)
                # local[name] = seq
            # else:
            local.create_dataset(name, data=seq)
        except:
            print("   ERROR: didn´t saved the sequence")
            pass
        finally:
            f.close()
            os.chdir(self.home)
        return

    def save_regs_thinwalls_hdf5(self, layer_name, islands: List[Island]):
        for isl in islands:
            island_group_name = f"/{layer_name}/{isl.name}"
            self.create_new_hdf5_group(f"{island_group_name}/thin_walls")
            self.delete_item_hdf5(island_group_name + "rest_of_picture_f1")
            self.save_img_hdf5(
                island_group_name, "rest_of_picture_f1", isl.rest_of_picture_f1
            )
            if len(isl.thin_walls.regions) > 0:
                island_tw_group_name = f"/{layer_name}/{isl.name}/thin_walls"
                self.save_img_hdf5(
                    island_tw_group_name,
                    "all_thin_walls",
                    isl.thin_walls.all_thin_walls,
                )
                self.save_img_hdf5(
                    island_tw_group_name, "all_origins", isl.thin_walls.all_origins
                )
                for reg in isl.thin_walls.regions:
                    tw_group_path = f"{island_tw_group_name}/{reg.name}"
                    self.delete_item_hdf5(tw_group_path)
                    self.create_new_hdf5_group(tw_group_path)
                    self.save_props_hdf5(tw_group_path, reg.__dict__)
                    self.save_img_hdf5(tw_group_path, f"img", reg.img)
                    self.save_img_hdf5(tw_group_path, f"origin", reg.origin)
                    self.save_img_hdf5(tw_group_path, f"line1", reg.contour_elements[0])
                    self.save_img_hdf5(tw_group_path, f"line2", reg.contour_elements[1])
                    self.save_img_hdf5(
                        tw_group_path, f"linebaixo", reg.contour_elements[3]
                    )
                    self.save_img_hdf5(
                        tw_group_path, f"linetopo", reg.contour_elements[2]
                    )
        return

    def save_regs_bridges_hdf5(self, layer_name, islands: List[Island]):
        for isl in islands:
            if np.sum(isl.rest_of_picture_f3) > 0:
                path_island = f"/{layer_name}/{isl.name}"
                self.save_img_hdf5(
                    path_island, "rest_of_picture_f3", isl.rest_of_picture_f3
                )
                path_island_bridges = f"{path_island}/bridges"
                self.delete_item_hdf5(f"{path_island_bridges}")
                self.create_new_hdf5_group(f"{path_island_bridges}")
                self.save_img_hdf5(
                    path_island_bridges, "all_bridges", isl.bridges.all_bridges
                )
                self.create_new_hdf5_group(f"{path_island_bridges}/offset_bridges")
                self.create_new_hdf5_group(f"{path_island_bridges}/zigzag_bridges")
                self.create_new_hdf5_group(f"{path_island_bridges}/cross_over_bridges")
                for reg in isl.bridges.offset_bridges:
                    path_region = f"{path_island_bridges}/offset_bridges/{reg.name}"
                    self.create_new_hdf5_group(path_region)
                    self.save_img_hdf5(path_region, f"img", reg.img)
                    self.save_img_hdf5(path_region, f"origin", reg.origin)
                    self.save_props_hdf5(path_region, reg.__dict__)
                for reg in isl.bridges.zigzag_bridges:
                    path_region = f"{path_island_bridges}/zigzag_bridges/{reg.name}"
                    self.create_new_hdf5_group(path_region)
                    self.save_img_hdf5(path_region, f"img", reg.img)
                    self.save_img_hdf5(path_region, f"origin", reg.origin)
                    self.delete_item_hdf5(path_region + f"/contour")
                    self.save_img_hdf5(path_region, f"contour", reg.contour)
                    self.save_props_hdf5(path_region, reg.__dict__)
                for reg in isl.bridges.cross_over_bridges:
                    path_region = f"{path_island_bridges}/cross_over_bridges/{reg.name}"
                    self.create_new_hdf5_group(path_region)
                    self.save_img_hdf5(path_region, f"img", reg.img)
                    self.save_img_hdf5(path_region, f"origin", reg.origin)
                    self.delete_item_hdf5(path_region + f"/contour")
                    self.save_img_hdf5(path_region, f"contour", reg.contour)
                    self.save_props_hdf5(path_region, reg.__dict__)
        return

    def save_regs_offsets_hdf5(self, layer_name, islands: List[Island]):
        for isl in islands:
            path_island = f"/{layer_name}/{isl.name}"
            # if np.sum(isl.rest_of_picture_f2) > 0:
            if len(isl.rest_of_picture_f2) != 0:
                self.save_img_hdf5(
                    path_island, "rest_of_picture_f2", isl.rest_of_picture_f2
                )
                path_island_offsets = f"{path_island}/offsets"
                self.delete_item_hdf5(path_island_offsets)
                self.create_new_hdf5_group(path_island_offsets)
                self.save_img_hdf5(
                    path_island_offsets,
                    "all_loops",
                    isl.offsets.all_valid_loops.astype(bool),
                )
                for reg in isl.offsets.regions:
                    reg_path = f"{path_island_offsets}/Reg_{reg.name:03d}"
                    self.create_new_hdf5_group(reg_path)
                    self.save_props_hdf5(reg_path, reg.__dict__)
                    self.save_img_hdf5(
                        reg_path,
                        "img",
                        reg.img.astype(bool),
                    )
                    self.create_new_hdf5_group(f"{reg_path}/loops")
                    for i, loop in enumerate(reg.loops):
                        self.save_img_hdf5(
                            f"{reg_path}/loops",
                            f"Lp_{i:03d}",
                            loop.route.astype(bool),
                        )
                        self.save_props_hdf5(
                            f"{reg_path}/loops/Lp_{i:03d}",
                            loop.__dict__,
                        )
        return

    def save_regs_zigzags_hdf5(self, layer_name, islands: List[Island]):
        for isl in islands:
            if hasattr(isl, "zigzags"):
                base_path = f"/{layer_name}/{isl.name}/zigzags"
                if np.sum(isl.rest_of_picture_f3) > 0:
                    self.delete_item_hdf5(base_path)
                    self.create_new_hdf5_group(base_path)
                    self.save_props_hdf5(base_path, isl.__dict__)
                    self.create_new_hdf5_group(f"{base_path}/internal_islands")
                    for int_isl in isl.zigzags.internal_islands:
                        if isinstance(int_isl.name, int):
                            int_isl.name = f"IN_SL_{int_isl.name:03d}"
                        sub_island_path = f"{base_path}/internal_islands/{int_isl.name}"
                        self.create_new_hdf5_group(sub_island_path)
                        self.save_img_hdf5(f"{sub_island_path}", "img", int_isl.img)
                        if np.sum(int_isl.large_areas) > 0:
                            self.save_img_hdf5(
                                f"{sub_island_path}",
                                "large_areas",
                                int_isl.large_areas,
                            )
                        if len(int_isl.l_regions) > 0:
                            internal_island_path = (
                                f"{base_path}/internal_islands/{int_isl.name}"
                            )
                            self.create_new_hdf5_group(internal_island_path)
                            for l_reg in int_isl.l_regions:
                                if isinstance(l_reg.name, int):
                                    l_reg.name = f"LRG_REG_{l_reg.name:03d}"
                                l_reg_path = (
                                    f"{internal_island_path}/l_regions/{l_reg.name}"
                                )
                                self.create_new_hdf5_group(l_reg_path)
                                self.save_img_hdf5(l_reg_path, "img", l_reg.img)
                                if np.sum(l_reg.route) > 0:
                                    self.save_img_hdf5(
                                        l_reg_path,
                                        "route",
                                        l_reg.route,
                                    )
                                    self.save_img_hdf5(
                                        l_reg_path,
                                        "no_w_route",
                                        l_reg.no_w_route,
                                    )
                                    self.save_img_hdf5(
                                        l_reg_path,
                                        "route_b",
                                        l_reg.route_b,
                                    )
                                    self.save_img_hdf5(
                                        l_reg_path,
                                        "no_w_route_b",
                                        l_reg.no_w_route_b,
                                    )
                                    self.save_img_hdf5(
                                        l_reg_path,
                                        "trail",
                                        l_reg.trail,
                                    )
                                    self.save_img_hdf5(
                                        l_reg_path,
                                        "trail_b",
                                        l_reg.trail_b,
                                    )
                                else:
                                    self.delete_item_hdf5(f"{l_reg_path}/route")
                                    self.delete_item_hdf5(f"{l_reg_path}/no_w_route")
                                    self.delete_item_hdf5(f"{l_reg_path}/route_b")
                                    self.delete_item_hdf5(f"{l_reg_path}/no_w_route_b")
                                    self.delete_item_hdf5(f"{l_reg_path}/trail")
                                    self.delete_item_hdf5(f"{l_reg_path}/trail_b")
                        else:
                            self.delete_item_hdf5(
                                f"{base_path}/internal_islands/{int_isl.name}/l_regions"
                            )
                        if len(int_isl.w_regions) > 0:
                            internal_island_path = (
                                f"{base_path}/internal_islands/{int_isl.name}"
                            )
                            self.create_new_hdf5_group(internal_island_path)
                            for w_reg in int_isl.w_regions:
                                if isinstance(w_reg.name, int):
                                    w_reg.name = f"WEAV_REG_{w_reg.name:03d}"
                                w_reg_path = (
                                    f"{internal_island_path}/w_regions/{w_reg.name}"
                                )
                                self.create_new_hdf5_group(w_reg_path)
                                self.save_img_hdf5(w_reg_path, "img", w_reg.img)
                                if np.sum(w_reg.route) > 0:
                                    self.save_img_hdf5(
                                        w_reg_path,
                                        "route",
                                        w_reg.route,
                                    )
                                    self.save_img_hdf5(
                                        w_reg_path,
                                        "no_w_route",
                                        w_reg.no_w_route,
                                    )
                                    self.save_img_hdf5(
                                        w_reg_path,
                                        "route_b",
                                        w_reg.route_b,
                                    )
                                    self.save_img_hdf5(
                                        w_reg_path,
                                        "no_w_route_b",
                                        w_reg.no_w_route_b,
                                    )
                                    self.save_img_hdf5(
                                        w_reg_path,
                                        "trail",
                                        w_reg.trail,
                                    )
                                    self.save_img_hdf5(
                                        w_reg_path,
                                        "trail_b",
                                        w_reg.trail_b,
                                    )
                                else:
                                    self.delete_item_hdf5(f"{w_reg_path}/route")
                                    self.delete_item_hdf5(f"{w_reg_path}/no_w_route")
                                    self.delete_item_hdf5(f"{w_reg_path}/route_b")
                                    self.delete_item_hdf5(f"{w_reg_path}/trail")
                                    self.delete_item_hdf5(f"{w_reg_path}/trail_b")
                                if np.sum(w_reg.origin) > 0:
                                    self.save_img_hdf5(
                                        w_reg_path,
                                        "origin",
                                        w_reg.origin,
                                    )
                                else:
                                    self.delete_item_hdf5(f"{w_reg_path}/origin")
                        else:
                            self.delete_item_hdf5(
                                f"{base_path}/internal_islands/{int_isl.name}/w_regions"
                            )

        return

    def save_routes_bridges_hdf5(self, layer_name, islands: List[Island]):
        for isl in islands:
            if np.sum(isl.rest_of_picture_f3) > 0:
                path_bridges = f"/{layer_name}/{isl.name}/bridges"
                if hasattr(isl, "bridges"):
                    for reg in isl.bridges.offset_bridges:
                        region_path = f"{path_bridges}/offset_bridges/{reg.name}"
                        self.save_img_hdf5(region_path, "route", reg.route.astype(bool))
                        self.save_img_hdf5(
                            region_path, f"trail", reg.trail.astype(bool)
                        )
                        self.save_props_hdf5(region_path, reg.__dict__)
                    for reg in isl.bridges.zigzag_bridges:
                        region_path = f"{path_bridges}/zigzag_bridges/{reg.name}"
                        self.save_img_hdf5(
                            region_path, f"route", reg.route.astype(bool)
                        )
                        self.save_img_hdf5(
                            region_path, f"route_b", reg.route_b.astype(bool)
                        )
                        self.save_img_hdf5(
                            region_path, f"trail", reg.trail.astype(bool)
                        )
                        self.save_img_hdf5(
                            region_path, f"trail_b", reg.trail_b.astype(bool)
                        )
                        self.save_props_hdf5(region_path, reg.__dict__)
                    for reg in isl.bridges.cross_over_bridges:
                        region_path = f"{path_bridges}/cross_over_bridges/{reg.name}"
                        self.save_img_hdf5(
                            region_path, f"route", reg.route.astype(bool)
                        )
                        self.save_img_hdf5(
                            region_path, f"route_b", reg.route_b.astype(bool)
                        )
                        self.save_img_hdf5(
                            region_path, f"trail", reg.trail.astype(bool)
                        )
                        self.save_img_hdf5(
                            region_path, f"trail_b", reg.trail_b.astype(bool)
                        )
                        self.save_props_hdf5(region_path, reg.__dict__)
        return

    def save_external_routes_hdf5(self, layer_name, islands: List[Island]):
        for isl in islands:
            element_path = f"/{layer_name}/{isl.name}/external_tree_route"
            self.delete_item_hdf5(element_path)
            self.create_new_hdf5_group(element_path)
            self.save_props_hdf5(element_path, isl.external_tree_route.__dict__)
            self.save_seq_hdf5(
                element_path, "sequence", isl.external_tree_route.sequence
            )
            self.save_seq_hdf5(element_path, "jumps", isl.external_tree_route.jumps)
            self.delete_item_hdf5(element_path + "/img")
            self.save_props_hdf5(f"/{layer_name}/{isl.name}", isl.__dict__)
            self.save_img_hdf5(element_path, "img", isl.external_tree_route.img)
        return

    def save_final_routes_hdf5(self, layer: Layer):
        layer_name = layer.name
        for isl in layer.islands:
            element_path = f"/{layer_name}/{isl.name}/island_route"
            self.delete_item_hdf5(element_path)
            self.create_new_hdf5_group(element_path)
            self.save_props_hdf5(element_path, isl.island_route.__dict__)
            self.save_seq_hdf5(element_path, "sequence", isl.island_route.sequence)
            self.save_seq_hdf5(element_path, "jumps", isl.island_route.jumps)
            self.delete_item_hdf5(element_path + "/img")
            self.save_props_hdf5(f"/{layer_name}/{isl.name}", isl.__dict__)
            self.save_img_hdf5(element_path, "img", isl.island_route.img)
        self.create_new_hdf5_group(f"/{layer_name}/layer_final_path")
        self.save_seq_hdf5(
            f"/{layer_name}/layer_final_path",
            "sequence",
            layer.layer_final_path.sequence,
        )
        self.save_seq_hdf5(
            f"/{layer_name}/layer_final_path", "jumps", layer.layer_final_path.jumps
        )
        self.save_props_hdf5(
            f"/{layer_name}/layer_final_path", layer.layer_final_path.__dict__
        )
        self.save_seq_hdf5(
            f"/{layer_name}/layer_final_path", "img", layer.layer_final_path.img
        )
        return

    def save_internal_routes_hdf5(self, layer_name, islands: List[Island]):
        for isl in islands:
            element_path = f"/{layer_name}/{isl.name}/internal_tree_route"
            self.delete_item_hdf5(element_path)
            self.create_new_hdf5_group(element_path)
            routes = isl.internal_tree_route
            if isinstance(routes, Path):
                self.save_props_hdf5(element_path, routes.__dict__)
                self.save_seq_hdf5(element_path, "sequence", routes.sequence)
                self.save_seq_hdf5(element_path, "jumps", routes.jumps)
                if len(routes.img) > 0:
                    self.save_img_hdf5(element_path, "img", routes.img)
            else:
                for route in routes:
                    print("   " + str(route))
                    self.save_seq_hdf5(
                        element_path, route.name + "_sequence", route.sequence
                    )
                    self.save_seq_hdf5(element_path, route.name + "_jumps", route.jumps)
            self.save_props_hdf5(f"/{layer_name}/{isl.name}", isl.__dict__)
            for intisl in isl.zigzags.internal_islands:
                self.save_props_hdf5(
                    f"/{layer_name}/{isl.name}/zigzags/internal_islands/{intisl.name}",
                    intisl.__dict__,
                )   
        return

    def save_thinwall_final_routes_hdf5(self, layer_name, islands: List[Island]):
        for isl in islands:
            element_path = f"/{layer_name}/{isl.name}/thinwalls_tree_route"
            self.create_new_hdf5_group(element_path)
            self.save_props_hdf5(element_path, isl.thinwalls_tree_route.__dict__)
            self.save_seq_hdf5(
                element_path, "sequence", isl.thinwalls_tree_route.sequence
            )
            self.save_seq_hdf5(element_path, "jumps", isl.thinwalls_tree_route.jumps)
            self.save_props_hdf5(f"/{layer_name}/{isl.name}", isl.__dict__)
            self.save_img_hdf5(element_path, "img", isl.thinwalls_tree_route.img)
        return

    def save_img_hdf5(self, path, name, img, type="bool"):
        os.chdir(self.output)
        f = h5py.File(self.save_file_name, "a")
        try:
            local = f.get(path)
            if local.get(name):
                local[name][...] = img.astype(local.get(name).dtype)
            else:
                local.create_dataset(name, compression="gzip", data=img)
        except:
            print("   ERROR: failed to save the image!")
            pass
        finally:
            f.close()
            os.chdir(self.home)
        return

    def delete_item_hdf5(self, path):
        os.chdir(self.output)
        f = h5py.File(self.save_file_name, "a")
        if not f.get(path):
            f.close()
            os.chdir(self.home)
            return
        else:
            try:
                del f[path]
                print(f"   Deleted: {path}")
            except:
                print("   error to delete")
                pass
            finally:
                f.close()
                os.chdir(self.home)
        return

    def call_slicer(
        self, file_name: str, path_input, dpi, first_layer_height, second_third_layer_height, fourth_beyond_layer_height
    ):
        """Calls the slicer script to slice the input file."""
        list_layers = []
        os.chdir(self.slicer)
        subprocess.run(["./run-single-model.sh", path_input, str(dpi),str(fourth_beyond_layer_height)])
        layers_imgs_names = self.list(origins=1)
        n_layers = len(layers_imgs_names)
        os.chdir(self.sliced)
        last_layer_height = 0
        for i, file_path in enumerate(layers_imgs_names):
            total_layer_height = last_layer_height + (
                first_layer_height if i == 0 else second_third_layer_height if i in [1, 2] else fourth_beyond_layer_height
            )
            img = imread(file_path, 0)
            if np.sum(img) > 0:
                layer = Layer()
                if i == 0:
                    layer.make_input_img(
                        f"L_{i:03d}", img, dpi, i % 4, total_layer_height, first_layer_height, n_layers
                    )
                elif i in [1, 2]:
                    layer.make_input_img(
                        f"L_{i:03d}", img, dpi, i % 4, total_layer_height, second_third_layer_height, n_layers
                    )
                else:
                    layer.make_input_img(
                        f"L_{i:03d}", img, dpi, i % 4, total_layer_height, fourth_beyond_layer_height, n_layers
                    )
            else:
                print(f"ERROR: Layer {i} is empty, skipping...")
                break
            last_layer_height = total_layer_height
            list_layers.append(layer)
        os.chdir(self.home)
        return list_layers

    def save_graph(self, graph: nx.Graph, filename: str):
        """Wrapper to save a graph in multiple formats."""
        os.chdir(self.output)
        try:
            path = self.output + "/" + filename

            outdir = os.path.dirname(path)
            if outdir and not os.path.isdir(outdir):
                os.makedirs(outdir, exist_ok=True)
            # nx.write_graphml(graph, path)
            # result = {"graphml": path}
            base, _ = os.path.splitext(path)
            gexf_path = f"{base}.gexf"
            a = nx.write_gexf(graph, gexf_path)
            print(f"Saved gexf: {path}")
        except Exception as e:
            print(f"Failed saving G1 graph exports: {e}")
        os.chdir(self.home)
        return

    def load_graph(self, filename: str):
        """Wrapper to save a graph in multiple formats."""
        try:
            dir_before = os.getcwd()
            os.chdir(self.output)
            G1 = nx.read_gexf(filename)
            print("✅ GEXF carregado com sucesso!")
            print(f"Nós: {G1.number_of_nodes()}")
            print(f"Arestas: {G1.number_of_edges()}")
            print("Primeiros nós:", list(G1.nodes(data=True))[:3])
        except Exception as e:
            print(f"❌ Erro: {e}")
        finally:
            os.chdir(dir_before)
        return G1


@dataclass
class WeldingProgram:
    name: str
    used_region: str
    filling_strategy: str
    bead_diameter: float
    bead_superposition: float
    travel_speed: float
    wire_speed: float
    voltage: float
    on_pause: float
    off_pause: float


class Config:
    def __init__(self, target_file):
        self.file = target_file
        self.lista_programas = []
        self.loadYamlConfigs()
        self.updateConfigs()

    def loadYamlConfigs(self):
        with open(self.file, "r") as file:
            try:
                lista = yaml.safe_load(file)["lista_programas"]
                self.lista_programas = lista
            except:
                pass

    def updateConfigs(self):
        lista_de_programas = []
        for prog in self.lista_programas:
            lista_de_programas.append(
                {
                    "name": prog["name"],
                    "used_region": prog["used_region"],
                    "filling_strategy": prog["filling_strategy"],
                    "bead_diameter": prog["bead_diameter"],
                    "bead_diameter_first_layer": prog["bead_diameter_first_layer"],
                    "bead_superposition": prog["bead_superposition"],
                    "travel_speed": prog["travel_speed"],
                    "wire_speed": prog["wire_speed"],
                    "voltage": prog["voltage"],
                    "on_pause": prog["on_pause"],
                    "off_pause": prog["off_pause"],
                }
            )
        configs = {
            "file": self.file,
            "lista_programas": lista_de_programas,
        }
        with open(self.file, "w") as file:
            yaml.dump(configs, file)

    def save_welding_program(
        self,
        name,
        used_region,
        filling_strategy,
        bead_diameter,
        bead_diameter_first_layer,
        bead_superposition,
        travel_speed,
        wire_speed,
        voltage,
        on_pause,
        off_pause,
    ):
        os.chdir(self.home)
        self.lista_programas.append(
            (
                WeldingProgram(
                    name=name,
                    used_region=used_region,
                    filling_strategy=filling_strategy,
                    bead_diameter=float(bead_diameter),
                    bead_diameter_first_layer=float(bead_diameter_first_layer),
                    bead_superposition=float(bead_superposition),
                    travel_speed=float(travel_speed),
                    wire_speed=float(wire_speed),
                    voltage=float(voltage),
                    on_pause=float(on_pause),
                    off_pause=float(off_pause),
                )
            ).__dict__
        )
        self.updateConfigs()

def dxf_to_pgm(dxf_path, retx, rety, output_path=None, dpi=300, unit_to_mm=None, margin_px=1):
    """Rasterize DXF geometry inside its outer frame, scaled to retx x rety mm."""
    # import ezdxf
    
    if dpi <= 0:
        raise ValueError("dpi must be greater than zero")
    if retx <= 0 or rety <= 0:
        raise ValueError("retx and rety must be greater than zero")
    if margin_px < 0:
        raise ValueError("margin_px cannot be negative")

    document = ezdxf_readfile(dxf_path)
    if unit_to_mm is None:
        drawing_units = document.header.get("$INSUNITS", 0)
        unit_to_mm = (
            ezdxf_units.conversion_factor(drawing_units, ezdxf_units.MM)
            if drawing_units
            else 1.0
        )
    if unit_to_mm <= 0:
        raise ValueError("unit_to_mm must be greater than zero")

    paths = []
    flattening_distance = 0.2 * 25.4 / (dpi * unit_to_mm)
    for entity in document.modelspace():
        try:
            entity_path = ezdxf_path.make_path(entity)
            vertices = np.asarray(
                list(entity_path.flattening(distance=flattening_distance, segments=8)),
                dtype=float,
            )
        except (AttributeError, TypeError, ValueError):
            continue
        if len(vertices) >= 2 and np.isfinite(vertices[:, :2]).all():
            paths.append(vertices[:, :2])

    if not paths:
        raise ValueError("The DXF contains no supported drawable modelspace geometry")

    all_points = np.concatenate(paths, axis=0)
    min_x, min_y = all_points.min(axis=0)
    max_x, max_y = all_points.max(axis=0)
    frame_width = max_x - min_x
    frame_height = max_y - min_y
    tolerance = max(frame_width, frame_height, 1.0) * 1e-8
    if frame_width <= tolerance or frame_height <= tolerance:
        raise ValueError("The DXF outer frame must have nonzero width and height")

    frame_edges = {
        "bottom": [],
        "top": [],
        "left": [],
        "right": [],
    }
    frame_entity_indices = set()
    for entity_index, vertices in enumerate(paths):
        for start, end in zip(vertices[:-1], vertices[1:]):
            x1, y1 = start
            x2, y2 = end
            if abs(y1 - min_y) <= tolerance and abs(y2 - min_y) <= tolerance:
                frame_edges["bottom"].append((min(x1, x2), max(x1, x2)))
                frame_entity_indices.add(entity_index)
            elif abs(y1 - max_y) <= tolerance and abs(y2 - max_y) <= tolerance:
                frame_edges["top"].append((min(x1, x2), max(x1, x2)))
                frame_entity_indices.add(entity_index)
            elif abs(x1 - min_x) <= tolerance and abs(x2 - min_x) <= tolerance:
                frame_edges["left"].append((min(y1, y2), max(y1, y2)))
                frame_entity_indices.add(entity_index)
            elif abs(x1 - max_x) <= tolerance and abs(x2 - max_x) <= tolerance:
                frame_edges["right"].append((min(y1, y2), max(y1, y2)))
                frame_entity_indices.add(entity_index)

    def edge_is_complete(intervals, edge_start, edge_end):
        covered_until = edge_start
        for interval_start, interval_end in sorted(intervals):
            if interval_start > covered_until + tolerance:
                return False
            covered_until = max(covered_until, interval_end)
        return covered_until >= edge_end - tolerance

    if not (
        edge_is_complete(frame_edges["bottom"], min_x, max_x)
        and edge_is_complete(frame_edges["top"], min_x, max_x)
        and edge_is_complete(frame_edges["left"], min_y, max_y)
        and edge_is_complete(frame_edges["right"], min_y, max_y)
    ):
        raise ValueError("The DXF must contain an axis-aligned rectangular outer frame")

    drawing_paths = [
        vertices
        for entity_index, vertices in enumerate(paths)
        if entity_index not in frame_entity_indices
    ]
    if not drawing_paths:
        raise ValueError("The DXF outer frame contains no drawable geometry")

    pixels_per_unit_x = retx * dpi / 25.4 / frame_width
    pixels_per_unit_y = rety * dpi / 25.4 / frame_height
    width = int(np.ceil(retx * dpi / 25.4)) + 2 * margin_px + 1
    height = int(np.ceil(rety * dpi / 25.4)) + 2 * margin_px + 1
    image = np.full((height, width), 255, dtype=np.uint8)

    for points in drawing_paths:
        pixels = np.column_stack(
            (
                np.rint((points[:, 0] - min_x) * pixels_per_unit_x + margin_px),
                np.rint((max_y - points[:, 1]) * pixels_per_unit_y + margin_px),
            )
        ).astype(np.int32)
        for start, end in zip(pixels[:-1], pixels[1:]):
            line(image, tuple(start), tuple(end), 0, 1, lineType=LINE_8)

    if output_path is None:
        output_path = os.path.splitext(dxf_path)[0] + ".pgm"
    if not imwrite(output_path, image):
        raise OSError(f"Could not write PGM file: {output_path}")
    return output_path

def gcode_to_dxf(gcode_path, output_path=None):
    """Convert linear G1 XY moves from a G-code file into a DXF polyline drawing."""
    if output_path is None:
        output_path = os.path.splitext(gcode_path)[0] + ".dxf"

    document = ezdxf_new("R2010")
    document.header["$INSUNITS"] = ezdxf_units.MM
    modelspace = document.modelspace()

    position = {"X": 0.0, "Y": 0.0, "Z": 0.0}
    absolute_mode = True
    unit_scale = 1.0
    motion_mode = None
    current_path = []
    path_count = 0

    def flush_path():
        nonlocal path_count
        if len(current_path) >= 2:
            modelspace.add_lwpolyline(current_path)
            path_count += 1
        current_path.clear()

    with open(gcode_path, "r", encoding="utf-8-sig", errors="replace") as gcode_file:
        for raw_line in gcode_file:
            line = re.sub(r"\([^)]*\)", "", raw_line).split(";", 1)[0]
            words = re.findall(
                r"([A-Z])\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:E[-+]?\d+)?)",
                line.upper(),
            )
            if not words:
                continue

            axes = {}
            for letter, value in words:
                number = float(value)
                if letter == "G":
                    if abs(number - 20.0) < 1e-9:
                        unit_scale = 25.4
                    elif abs(number - 21.0) < 1e-9:
                        unit_scale = 1.0
                    elif abs(number - 90.0) < 1e-9:
                        absolute_mode = True
                    elif abs(number - 91.0) < 1e-9:
                        absolute_mode = False
                    elif abs(number - 0.0) < 1e-9:
                        motion_mode = 0
                    elif abs(number - 1.0) < 1e-9:
                        motion_mode = 1
                    elif abs(number - 2.0) < 1e-9 or abs(number - 3.0) < 1e-9:
                        motion_mode = None
                        flush_path()
                    elif number in (28.0, 30.0, 53.0, 92.0):
                        motion_mode = None
                        flush_path()
                elif letter in position:
                    axes[letter] = number * unit_scale

            if not axes or motion_mode is None:
                continue

            old_xy = (position["X"], position["Y"])
            for axis, value in axes.items():
                position[axis] = value if absolute_mode else position[axis] + value
            new_xy = (position["X"], position["Y"])

            if motion_mode == 0:
                flush_path()
            elif "X" in axes or "Y" in axes:
                if not current_path:
                    current_path.append(old_xy)
                if new_xy != current_path[-1]:
                    current_path.append(new_xy)
            elif "Z" in axes:
                flush_path()

    flush_path()
    if path_count == 0:
        raise ValueError("The G-code contains no drawable G1 XY movements")

    document.saveas(output_path)
    return output_path
