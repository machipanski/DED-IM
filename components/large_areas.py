from __future__ import annotations
from multiprocessing.spawn import old_main_modules
from os import path
from readline import append_history_file
from timeit import repeat
from skimage import morphology
from components import bottleneck, path_tools
from components import images_tools as it
from components import points_tools as pt
from components import skeleton as sk
from components import points_tools as pt
from components import morphology_tools as mt
import cv2
from cv2 import getStructuringElement, MORPH_RECT, boundingRect
from components.timer import Timer
from typing import TYPE_CHECKING, List
from scipy.ndimage import distance_transform_edt
from skimage.measure import label
from skimage.feature import corner_harris, corner_peaks
from skimage.morphology import disk, convex_hull_image
from skimage.segmentation import watershed
import itertools
import copy
import numpy as np
import networkx as nx

if TYPE_CHECKING:
    from components.files import System_Paths


class DivisionLine:
    def __init__(self, name, img, procedence, y_line, xs_line):
        self.name = name
        self.img = img
        self.procedence = procedence
        self.y = y_line
        self.xs = xs_line


class ShadowArea:
    def __init__(self, name, img):
        self.name = name
        self.img = img
        self.viz_up = []
        self.viz_down = []
        self.remove = 0
        self.unite_with = []


class WeavebleArea:
    def __init__(self, name, img, iwc, divisor):
        self.name = name
        self.img = img
        self.img_w_connections = iwc
        self.divisor = divisor
        # self.remove = 0
        # self.unite_with = []


class Sub_island:
    def __init__(self, name, img, **kwargs):
        self.name = name
        self.img = img
        self.routes = []
        self.areas_somadas = []
        self.corte_inicial = []
        self.all_lines_corte = []
        self.lines_corte = []
        self.w_regions = []
        self.l_regions = []
        self.evento_limite = []
        self.weaveble_areas = []
        self.large_areas = []
        if kwargs:
            for key, value in kwargs.items():
                setattr(self, key, value)

    def create_shadow_img(self, path_radius):
        """O conceito da imagem de sombras é uma operação de labeling para cada line dos dois lados
        dessa forma conseguimeos ver as "sombras" se iluminarmos a mesma imagem nos dois sentidos
        """
        # img = copy.deepcopy(self.large_areas)
        img = self.large_areas
        shadows = []
        while np.sum(img) > 0:
            shadow_img_dir = np.zeros_like(img, int)
            shadow_img_esq = np.zeros_like(img, int)
            for index, line in enumerate(img[0:]):
                labeled_line_dir = label(line, connectivity=1)
                labeled_line_esq = label(np.flip(line), connectivity=1)
                shadow_img_dir[index] = labeled_line_dir
                shadow_img_esq[index] = np.flip(labeled_line_esq)
            shadow_img_dir_dd = shadow_img_dir == 1
            shadow_img_esq_dd = shadow_img_esq == 1
            candidates_d, _, num = it.divide_by_connected(shadow_img_dir_dd)
            candidates_e, _, num = it.divide_by_connected(shadow_img_esq_dd)
            candidates = candidates_d + candidates_e
            sums = [np.sum(x) for x in candidates]
            all_ones = candidates[np.argmax(sums)]
            shadows.append(all_ones)
            img = np.logical_and(img, np.logical_not(all_ones))
        new_shadow_img = it.sum_imgs_colored(shadows)
        shadows_after_rejoined, labeled_shadows, num = it.divide_by_connected(
            new_shadow_img
        )
        final_areas = []
        for i, area in enumerate(shadows_after_rejoined):
            final_areas.append(ShadowArea(i, area))
            shadow_img = it.sum_imgs_colored([x.img for x in final_areas])
        return new_shadow_img, final_areas

    def unite_monotonic_shadow_areas(self, areas):
        """Toda área com apenas um vizinho acima e abaixo é listada
        depois estas são eliminadas e a sua imagem usada em um novo mapeamento
        passando um label nele é possível re-separar as áreas que estavam quebradas"""
        areas_cleaned = []
        to_remove_areas = np.zeros_like(areas[0].img)
        for a in areas:
            if len(a.viz_up) <= 1 and len(a.viz_down) <= 1:
                to_remove_areas = np.logical_or(to_remove_areas, a.img)
                a.remove = 0
            else:
                areas_cleaned.append(a)
        separated_imgs, _, _ = it.divide_by_connected(to_remove_areas)
        for i in separated_imgs:
            areas_cleaned.append(ShadowArea("teste", i))
        for i, a in enumerate(areas_cleaned):
            a.name = i
        return areas_cleaned, it.sum_imgs_colored([x.img for x in areas_cleaned])

    def divide_small_shadow_areas(self, areas, path_radius):
        lista_de_pequenas = []
        new_list_areas = []
        for a in areas:
            erodida = mt.erosion(a.img, kernel_size=path_radius)
            if np.sum(erodida) < 1:
                lista_de_pequenas.append(a.name)
            else:
                new_list_areas.append(a)
        if len(lista_de_pequenas) == 0:
            pass
        else:
            subareas = np.zeros_like(areas[0].img, int)
            for p in lista_de_pequenas:
                if len(areas[p].viz_up) > 1:
                    for viz in areas[p].viz_up:
                        contato = areas[viz].img[:-1].astype(int) & areas[p].img[
                            1:
                        ].astype(int)
                        max_c, min_c = pt.max_e_min_coords_img(contato, 1)
                        B = np.zeros_like(areas[0].img)
                        B[:, min_c : max_c + 1] = 1
                        subareas = np.add(
                            subareas, np.logical_and(B, areas[p].img).astype(int)
                        )
                if len(areas[p].viz_down) > 1:
                    for vizD in areas[p].viz_down:
                        contato = areas[p].img[:-1].astype(int) & areas[vizD].img[
                            1:
                        ].astype(int)
                        max_c, min_c = pt.max_e_min_coords_img(contato, 1)
                        B = np.zeros_like(areas[0].img)
                        B[:, min_c : max_c + 1] = 1
                        subareas = np.add(
                            subareas, np.logical_and(B, areas[p].img).astype(int) * 10
                        )
            divs = []
            shadows = np.unique(subareas)
            shadows = shadows[1:]
            for s in shadows:
                divs.append(subareas == s)
            for d in divs:
                labeled_divs, _, _ = it.divide_by_connected(d)
                for ld in labeled_divs:
                    new_list_areas.append(ShadowArea("teste", ld))
            for i, a in enumerate(new_list_areas):
                a.name = i
        return new_list_areas

    def analyze_images_with_erosion(self, areas, path_radius):
        """
        Analyzes a list of binary images. For each image, computes the difference between
        the image and its erosion by a structuring element of path_radius diameter.
        For each connected body in the difference, if the number of pixels is greater
        than the size of the structuring element, appends the body to a list.

        Args:
            images (list of numpy.ndarray): List of binary images (values 0 and 1).
            path_radius (int): Radius of the structuring element used for erosion.

        Returns:
            list of numpy.ndarray: List of connected bodies that meet the size criteria.
        """
        result_bodies = []
        images = [x.img for x in areas]
        structuring_element = mt.disk(path_radius)
        structuring_element_size = np.sum(structuring_element)
        for image in images:
            eroded_image = mt.erosion(image, kernel_size=1.25 * path_radius)
            if np.sum(eroded_image) > 0:
                reconstructed_image = mt.dilation(
                    eroded_image, kernel_size=1.25 * path_radius
                )
                difference = np.logical_and(image, np.logical_not(reconstructed_image))
                aaa, labeled_image, num_features = it.divide_by_connected(difference)
                for region_id in range(1, num_features + 1):
                    connected_body = labeled_image == region_id
                    connected_body = mt.opening(
                        connected_body, kernel_size=path_radius * 0.5
                    )
                    if np.sum(connected_body) > 0:
                        y_coords_rec, x_coords_rec = np.nonzero(connected_body)
                        x_size_rec = np.max(x_coords_rec) - np.min(x_coords_rec)
                        if (
                            np.sum(connected_body) > 2 * structuring_element_size
                            and x_size_rec > path_radius * 4
                        ):
                            result_bodies.append(labeled_image == region_id)
        if len(result_bodies) > 0:
            aaaaa = it.sum_imgs_colored(result_bodies)
            counter = len(areas)
            for i, j in itertools.product(areas, result_bodies):
                if np.sum(np.logical_and(i.img, j)) > 0:
                    indx = areas.index(i)
                    areas[indx].img = np.logical_and(i.img, np.logical_not(j))
                    areas.append(ShadowArea(counter, j))
        return areas

    def weaveble_large_areas(
        self,
        path_radius: int,
        zigzags_bridges: List[bottleneck.Bridge],
        large_weaving_limmit,
    ):
        def medial_axis_w_better_corners():
            _, _, highlight_corners = decompose_pol_cont_by_corners(
                mt.detect_contours(internal_area_opened, return_img=True)[1],
                threshold_rel=0.15,
                return_points=True,
            )
            highlight_corners_img = mt.dilation(
                it.points_to_img(highlight_corners, np.zeros_like(self.img)),
                kernel_size=1,
            )
            mat, norm_dist_map, _, norm_trunk_imgs = sk.medial_axis_transform(
                np.logical_or(internal_area_opened, highlight_corners_img),
                normalize_by=path_radius,
                hi_sensibility=True,
            )
            degenerations = mt.find_crosses(mat, np.zeros_like(mat))
            if np.sum(degenerations) > 0:
                mat = mt.dilation(mat, kernel_size=2)
                mat = mt.thinning(mat)
            return mat, norm_dist_map, norm_trunk_imgs

        def segment_skeleton_by_distances():
            big_parts = sk.break_too_big_parts(
                norm_trunk_imgs,
                norm_dist_map,
                large_weaving_limmit,
                reversed=True,
            )
            origin_candidates = it.filter_segments_img_by_length(
                big_parts,
                path_radius * large_weaving_limmit,
            )
            reduced_origins = [
                sk.reduce_origin(oc, large_weaving_limmit, norm_dist_map, inversed=True)
                for oc in origin_candidates
            ]
            norm_reduced_origins = [y[0] for y in reduced_origins]
            all_norm_reduced_origins = it.sum_imgs_colored(norm_reduced_origins)
            if len(all_norm_reduced_origins) > 0:
                removing_big_area_trunks = np.add(
                    (all_norm_reduced_origins > 0).astype(np.uint8),
                    (mat > 0).astype(np.uint8),
                )
                smaller_areas_trunks = removing_big_area_trunks == 1
            else:
                smaller_areas_trunks = mat > 0
                all_norm_reduced_origins = np.zeros_like(mat)
            smaller_areas_trunks_separated, _, _ = it.divide_by_connected(
                smaller_areas_trunks
            )
            smaller_areas_trunks_separated = it.filter_segments_img_by_length(
                smaller_areas_trunks_separated, path_radius * large_weaving_limmit
            )
            big_areas_flag = np.sum((all_norm_reduced_origins > 0).astype(np.uint8)) > 0
            return big_areas_flag, it.sum_imgs_colored(
                [
                    (all_norm_reduced_origins > 0).astype(np.uint8),
                    *smaller_areas_trunks_separated,
                ]
            )

        def segment_area_by_labels():
            labels_before_divisor2 = mt.grassfire_wave(
                segs_labeled, internal_area_opened, kernel_size=6
            )
            too_large_areas = labels_before_divisor2 == 1
            too_large_areas = convex_hull_image(too_large_areas)
            too_large_areas = np.logical_and(too_large_areas, internal_area_opened)
            smaller_areas = it.image_subtract(internal_area_opened, too_large_areas)
            smaller_areas = it.filter_img_elements_by_openess(
                smaller_areas, radius=path_radius
            )
            smaller_areas, smaller_areas_labels, _ = it.divide_by_connected(
                smaller_areas
            )
            return too_large_areas, smaller_areas

        all_bridges_img = it.sum_imgs([x.img for x in zigzags_bridges])
        internal_area = self.img
        if len(zigzags_bridges) > 0:
            internal_area = it.sum_imgs(
                [x.img for x in zigzags_bridges] + [internal_area]
            )
        internal_area_opened = it.take_the_bigger_area(internal_area)
        mat, norm_dist_map, norm_trunk_imgs = medial_axis_w_better_corners()
        flag_big, segs_labeled = segment_skeleton_by_distances()
        if flag_big:
            too_large_areas, smaller_areas = segment_area_by_labels()
        # mat = np.logical_and(mat, np.logical_not(too_large_areas))
        else:
            too_large_areas = np.zeros_like(internal_area_opened)
            smaller_areas = [internal_area_opened]
        # divisor = sk.medial_axis(
        #     mt.opening(internal_area_opened, kernel_size=path_radius / 4),
        #     min_seg_length=0,
        # )
        divisor = mat.astype(bool)
        w_areas = []
        w_areas_W_connections = []
        w_areas_divisors = []
        for i, area in enumerate(smaller_areas):
            original_separator = np.logical_and(area, divisor)
            # area_image_oppened = it.image_subtract(
            #     mt.opening(
            #         np.logical_or(area, too_large_areas), kernel_size=path_radius
            #     ),
            #     too_large_areas,
            # )
            # atual_separator, _, _, _ = sk.medial_axis_transform(
            #     area_image_oppened,
            # )
            area_image = it.image_subtract(
                np.logical_or(area, too_large_areas), too_large_areas
            )
            atual_separator, _, _, _ = sk.medial_axis_transform(area_image)
            correspondence = np.sum(np.logical_and(original_separator, atual_separator))
            percentage = correspondence / np.sum(original_separator)
            if percentage < 0.7:
                divisor = np.logical_and(divisor, np.logical_not(area))
                divisor = np.logical_or(divisor, atual_separator)
                w_areas_W_connections.append(area)
            else:
                w_areas_W_connections.append(np.logical_or(area, too_large_areas))
            if np.sum(all_bridges_img) > 0:
                area = it.image_subtract(area, all_bridges_img)
            w_areas.append(area)
            w_areas_divisors.append(np.logical_and(area, divisor))

        weaveble_areas = []
        for lbl in range(len(w_areas)):
            weaveble_areas.append(
                WeavebleArea(
                    lbl,
                    w_areas[lbl],
                    w_areas_W_connections[lbl],
                    w_areas_divisors[lbl],
                )
            )

        for wa in weaveble_areas:
            wa.divisor = sk.extend_origins_perpendicular_to_border(
                wa.img, wa.divisor, path_radius
            )
        self.weaveble_areas = weaveble_areas
        self.large_areas = too_large_areas
        final_division = it.sum_imgs_colored(
            [too_large_areas]
            + [x.img for x in weaveble_areas]
            + [x.divisor for x in weaveble_areas]
        )
        return

    def weaveble_channels(self, path_radius, zigzags_bridges: List[bottleneck.Bridge]):
        def area_divisor(area_img, division_img):
            divided_area = np.logical_and(
                area_img,
                np.logical_not(
                    mt.closing(
                        mt.dilation(division_img, kernel_size=1),
                        kernel_size=5,
                    )
                ),
            )
            return divided_area

        all_bridges_img = it.sum_imgs([x.img for x in zigzags_bridges])
        valid_channel_count = 0
        for we_area in self.weaveble_areas:
            divided_area = area_divisor(we_area.img, we_area.divisor)
            divided_area_connected = area_divisor(
                we_area.img_w_connections, we_area.divisor
            )
            sem_galhos_new, _, _ = sk.medial_axis(
                divided_area_connected.astype(bool),
                return_dist_map=True,
                min_seg_length=path_radius,
                min_seg_distance=0,
                return_segment_objects=True,
            )
            divided_area = it.filter_img_elements_by_openess(
                divided_area, radius=path_radius / 2
            )
            channels, channels_labels, b = it.divide_by_connected(divided_area)
            medial_axis_by_channel = np.multiply(channels_labels, sem_galhos_new)
            for i, channel in enumerate(channels):
                this_guideline = medial_axis_by_channel == (i + 1)
                segmented_img, segment_objects = sk.segment_skeleton(this_guideline)
                pruned_img = copy.deepcopy(this_guideline)
                pruned_img, segmented_img, segment_objects = sk.prune(
                    pruned_img, segment_objects, 3 * path_radius, iterative_prune=2
                )
                secondary_objects, _, BBB = sk.segment_sort(
                    this_guideline, segment_objects
                )
                count = 0
                while len(secondary_objects) > 2:
                    secondary_lists = pt.multiple_contours_to_list(secondary_objects)
                    values = [len(seg) for seg in secondary_lists]
                    j = np.argmin(values)
                    pruned_img = it.image_subtract(
                        pruned_img,
                        it.points_to_img(secondary_lists[j], np.zeros_like(self.img)),
                    )
                    segmented_img, segment_objects = sk.segment_skeleton(pruned_img)
                    secondary_objects, _, BBB = sk.segment_sort(
                        pruned_img, segment_objects
                    )
                    count += 1
                    if count > 20:
                        break
                fillings = sk._iterative_prune(pruned_img, 10)
                seg_imgs = np.zeros_like(self.img)
                seg_imgs = it.sum_imgs(
                    [seg_imgs]
                    + [
                        it.points_to_img(line, np.zeros_like(self.img))
                        for line in pt.multiple_contours_to_list(segment_objects)
                    ]
                )
                guide_line = np.logical_or(seg_imgs, fillings)
                if np.sum(all_bridges_img) > 0:
                    channel = np.logical_and(channel, np.logical_not(all_bridges_img))
                    guide_line = np.logical_and(
                        guide_line, np.logical_not(all_bridges_img)
                    )
                if np.sum(channel) > 0:
                    self.w_regions.append(
                        ZigZag(valid_channel_count, channel, origin=guide_line)
                    )
                    valid_channel_count += 1
        alabels = it.sum_imgs_colored([r.img for r in self.w_regions])
        guides = it.sum_imgs_colored([r.origin for r in self.w_regions])
        aaaaa = it.sum_imgs([alabels, guides * 5])
        aaaaaa = it.sum_imgs([alabels, mt.dilation(guides, kernel_size=path_radius)])
        return

    def weaveble_monotonic(self, path_radius, large_weaving_limmit):
        """Split each monotonic region into equal-width X-oriented strips."""
        if path_radius <= 0 or large_weaving_limmit <= 0:
            raise ValueError("path_radius and large_weaving_limmit must be positive")

        target_width = large_weaving_limmit * 2 * path_radius
        next_name = len(self.l_regions)
        new_l_regions = []

        non_empty_regions = [region for region in self.l_regions if np.any(region.img)]
        if not non_empty_regions:
            self.l_regions = []
            return self.l_regions

        for l_region in self.l_regions:
            region_points = [np.nonzero(l_region.img)[1]]
            min_x = int(min(np.min(points) for points in region_points))
            max_x = int(max(np.max(points) for points in region_points))
            total_width = max_x - min_x + 1
            n_strips = max(1, int(np.ceil(total_width / target_width)))
            strip_boundaries = np.rint(
                np.linspace(min_x, max_x + 1, n_strips + 1)
            ).astype(int)
            for strip_index in range(n_strips):
                strip_min_x = strip_boundaries[strip_index]
                strip_max_x = strip_boundaries[strip_index + 1]
                strip = l_region.img.copy()
                strip[:, :strip_min_x] = 0
                strip[:, strip_max_x:] = 0
                if np.sum(strip) == 0:
                    continue
                separated_strips, labeled_strip, n = it.divide_by_connected(strip)
                if n > 1:
                    for s in separated_strips:
                        new_l_regions.append(ZigZag(next_name, s, origin=s.copy()))
                        next_name += 1
                else:
                    new_l_regions.append(ZigZag(next_name, strip, origin=strip.copy()))
                next_name += 1
        strips_labeled = it.sum_imgs_colored([r.img for r in new_l_regions])
        self.l_regions = new_l_regions
        return self.l_regions

    def scan_monotonic(self, path_radius, ideal_sum):
        # large_areas = self.large_areas
        shadow_img, areas = self.create_shadow_img(path_radius)
        areas = self.analyze_images_with_erosion(areas, path_radius)
        divided_small_img = it.sum_imgs_colored([x.img for x in areas])
        areas = it.neighborhood_imgs(areas)
        if len(areas) > 1:
            monotonic_regions, self.large_areas, self.areas_somadas = (
                self.unite_small_monotonic_areas(areas, path_radius / 4, ideal_sum)
            )
            aaaaaaaaaa = self.large_areas
            for i, mr in enumerate(monotonic_regions):
                if np.sum(mt.opening(mr.img, kernel_size=path_radius)) > 0:
                    self.l_regions.append(ZigZag(i, mr.img))
        else:
            if np.sum(mt.opening(self.img, kernel_size=path_radius * 2)) > 0:
                # self.weaveble_channels = self.img
                self.areas_somadas = self.large_areas
                self.l_regions.append(ZigZag(0, areas[0].img))
        # aaaaaaa = it.sum_imgs_colored([x.img for x in self.regions])
        return

    def trace_divisions(self, rest_of_picture_f2, base_frame, limites):
        mudancas_line = []
        labeled_img = []
        for i in np.arange(0, limites[1]):
            line = rest_of_picture_f2[i]
            _, labeled_line, changes = it.divide_by_connected(line)
            mudancas_line.append(changes)
            labeled_img.append(labeled_line)
        evento_limite = []
        line_ant = 0
        for i in np.arange(0, len(mudancas_line)):
            line_now = mudancas_line[i]
            if line_now > line_ant:
                evento_limite[-1] = 1
                evento_limite.append(0)
            elif line_now < line_ant:
                evento_limite.append(-1)
            elif line_now == line_ant and i > 0:
                flag = 0
                for j in np.arange(0, limites[0]):
                    if labeled_img[i][j] != 0:
                        if (
                            labeled_img[i][j] != labeled_img[i][j - 1]
                            and labeled_img[i][j - 1] != 0
                        ):
                            flag = 1
                if flag:
                    evento_limite[-1] = 1
                    evento_limite.append(0)
                else:
                    evento_limite.append(0)
            else:
                evento_limite.append(0)
            line_ant = line_now
        all_div_lines = np.zeros(base_frame)
        for i in np.arange(0, limites[1]):
            if evento_limite[i] != 0:
                all_div_lines[i] = 1
        all_div_lines = np.logical_and(all_div_lines, rest_of_picture_f2)
        evento_limite_reduct = []
        for l in np.arange(0, len(evento_limite)):
            if evento_limite[l] != 0:
                evento_limite_reduct.append([l, evento_limite[l]])
        evento_limite_reduct = np.unique(evento_limite_reduct, axis=0)
        lines, _, n_lines_corte = it.divide_by_connected(all_div_lines)
        procedencia = 0
        for i in np.arange(0, n_lines_corte):
            line_points = np.nonzero(lines[i])
            y_line = np.unique(line_points[0])
            if len(y_line) > 1:
                coords = pt.x_y_para_pontos(line_points)
                n_points = []
                for y in y_line:
                    n_points.append(len(list(filter(lambda x: x[0] == y, coords))))
                y_line = y_line[np.argmax(n_points)]
                line_points = list(filter(lambda x: x[0] == y_line, coords))
                line_points = [
                    [x[0] for x in line_points],
                    [x[1] for x in line_points],
                ]
            xs_line = [
                np.min(np.unique(line_points[1])),
                np.max(np.unique(line_points[1])),
            ]
            for evento in evento_limite_reduct:
                if y_line == evento[0]:
                    procedencia = evento[1]
            self.lines_corte.append(
                DivisionLine(i, lines[i], procedencia, y_line, xs_line)
            )
        return all_div_lines

    def unite_small_monotonic_areas(
        self, areas: List[ShadowArea], path_radius, ideal_sum
    ):
        def max_fit_inside(area, path_radius, ideal_sum):
            max_radius = np.max(distance_transform_edt(area))
            sum_area = np.sum(area)
            return max_radius / path_radius, sum_area / ideal_sum

        divided_small_img = it.sum_imgs_colored([x.img for x in areas])
        monotonic_regions = copy.deepcopy(areas)
        for i in np.arange(0, len(monotonic_regions)):
            radius_pctg, _ = max_fit_inside(
                monotonic_regions[i].img, path_radius, ideal_sum
            )
            if radius_pctg < 2:
                monotonic_regions[i].remove = True
        for region in monotonic_regions:
            if region.remove:
                vizinhos = region.viz_down + region.viz_up
                if not vizinhos == []:
                    interface_sizes = []
                    for v in vizinhos:
                        composed_image = np.add(
                            region.img, monotonic_regions[v].img * 2
                        )
                        interface = path_tools.draw_interface(composed_image, 1)
                        interface_sizes.append(np.sum(interface))
                    # vizinho_escolhido = vizinhos[np.argmax(interface_sizes)]
                    vizinho_escolhido = vizinhos[np.argmax(interface_sizes)]
                    region.unite_with = vizinho_escolhido
                    if monotonic_regions[vizinho_escolhido].unite_with:
                        destiny = monotonic_regions[vizinho_escolhido].unite_with
                    else:
                        destiny = vizinho_escolhido
                    new_img = np.logical_or(region.img, monotonic_regions[destiny].img)
                    monotonic_regions[destiny].img = new_img
                    region.img = new_img
                    if vizinho_escolhido in region.viz_down:
                        region.viz_down == monotonic_regions[vizinho_escolhido].viz_down
                    if vizinho_escolhido in region.viz_up:
                        region.viz_up == monotonic_regions[vizinho_escolhido].viz_up
        monotonic_regions = list(filter(lambda x: x.remove == False, monotonic_regions))
        new_labeled = np.zeros_like(monotonic_regions[0].img)
        for i in np.arange(0, len(monotonic_regions)):
            fragmento = monotonic_regions[i].img.astype(np.uint) * (i + 1)
            new_labeled = np.add(new_labeled, fragmento)
        labeled_monotonic_regions = new_labeled
        areas_somadas = np.zeros_like(monotonic_regions[0].img)
        for a in monotonic_regions:
            areas_somadas = np.add(areas_somadas, a.img)
        return monotonic_regions, labeled_monotonic_regions, areas_somadas


class ZigZag:
    def __init__(self, name, img, **kwargs):
        self.name = name
        self.img = img
        self.route = []
        self.route_b = []
        self.no_w_route = []
        self.no_w_route_b = []
        self.trail = []
        self.center = []
        self.remove = False
        self.region_path_radius = 0
        self.origin = []
        if kwargs:
            for key, value in kwargs.items():
                setattr(self, key, value)
        return

    def make_internal_border(
        self, internal, filled_external_borders, eroded, origin_axis, path_radius_bridg
    ):
        def make_closest_path_to(
            internal_borders, original_line, start_orig, end_orig, internal_extreme
        ):
            distance_map = np.multiply(
                internal_borders, distance_transform_edt(np.logical_not(original_line))
            )
            start_ci, _ = pt.closest_point(start_orig, internal_extreme)
            internal_extreme.remove(start_ci)
            end_ci, _ = pt.closest_point(end_orig, internal_extreme)
            internal_extreme.remove(end_ci)
            G = path_tools.img_to_graph_com_distancias(distance_map)
            _, path1 = nx.bidirectional_dijkstra(G, tuple(start_ci), tuple(end_ci))
            line_ci = it.points_to_img(path1, np.zeros_like(internal_borders))
            return line_ci

        internal = np.logical_or(internal, origin_axis)
        _, internal_borders = mt.detect_contours(internal, return_img=True)
        internal_borders = np.logical_and(internal_borders, filled_external_borders)
        _, labeled, labeled_n = it.divide_by_connected(internal_borders)
        divided_contour = it.image_subtract(
            internal_borders, mt.dilation(origin_axis, kernel_size=1)
        )
        [line_ci1, line_ci2], labeled_divided, num = it.divide_by_connected(
            divided_contour != 0
        )
        return line_ci1, line_ci2

    def find_center(self):
        contour = mt.detect_contours(self.img)
        contour = pt.contour_to_list(contour)
        self.center = pt.points_center(contour)

    def get_no_w_route(self):
        if np.size(self.no_w_route) == 0:
            self.no_w_route = copy.deepcopy(self.route)
        return self.no_w_route

    def get_no_w_route_b(self):
        if np.size(self.no_w_route_b) == 0:
            self.no_w_route_b = copy.deepcopy(self.route_b)
        return self.no_w_route_b


class ZigZagRegions:
    """Caminho fechado individual por ZigueZague"""

    def __init__(self):
        self.regions = []
        self.all_zigzags = []
        self.internal_islands = []
        self.zigzags_graph = []
        self.zigzags_mst = []
        self.pos_zigzag_nodes = []
        self.all_zigzags = []

    def create_oscilatory_inner(
        self,
        base_frame,
        path_radius_larg,
        mask_full_larg,
        sob_in,
        sob_out,
        sob_zig,
        sob_i_weav,
        internal_weaving,
        isl_img,
    ):
        if internal_weaving:
            mask_line = np.zeros(np.add(mask_full_larg.shape, [4, 4]))
            mask_line[:, int(mask_full_larg.shape[0] / 2)] = 1
            # old_zigzag = all_internal_routes(macro_areas, base_frame)
            path_radius_nosuperposition = round(
                (path_radius_larg * 2 * (sob_zig / 100)) / 2
            )
            all_new_zigzags = np.zeros(base_frame)
            all_new_zigzags_b = np.zeros(base_frame)
            all_connected_fails = np.zeros(base_frame)
            all_connected_fails_b = np.zeros(base_frame)
            with Timer("   Finding internal voids"):
                for int_isl in self.internal_islands:
                    for region in int_isl.l_regions:
                        original_route = copy.deepcopy(region.no_w_route)
                        region.route, connected_fails = weave_route(
                            original_route,
                            region.img,
                            path_radius_larg,
                            path_radius_nosuperposition,
                            sob_in,
                            sob_out,
                            sob_i_weav,
                            isl_img,
                        )
                        original_route_b = copy.deepcopy(region.no_w_route_b)
                        region.route_b, connected_fails_b = weave_route(
                            original_route_b,
                            region.img,
                            path_radius_larg,
                            path_radius_nosuperposition,
                            sob_in,
                            sob_out,
                            sob_i_weav,
                            isl_img,
                        )
                        region.trail = mt.dilation(
                            region.route.astype(np.uint8),
                            kernel_size=path_radius_larg,
                        )
                        region.trail_b = mt.dilation(
                            region.route_b.astype(np.uint8),
                            kernel_size=path_radius_larg,
                        )
                        all_new_zigzags = np.logical_or(region.route, all_new_zigzags)
                        all_new_zigzags_b = np.logical_or(
                            region.route_b, all_new_zigzags_b
                        )
                        all_connected_fails = np.logical_or(
                            connected_fails, all_connected_fails
                        )
                        all_connected_fails_b = np.logical_or(
                            connected_fails_b, all_connected_fails_b
                        )
        return (
            all_new_zigzags,
            all_new_zigzags_b,
            all_connected_fails,
            all_connected_fails_b,
        )

    def create_oscilatory_outer(
        self,
        macro_areas_weaved,
        base_frame,
        path_radius_larg,
        sob_in,
        sob_out,
        sob_zig,
        sob_i_weav,
        internal_weaving,
        isl_img,
        bridge_regions,
        connected_fails_inner,
        route_b_flag=False,
        old_zigzag=None,
    ):
        if not internal_weaving:
            return np.zeros(base_frame)
        path_radius_nosuperposition = round(
            (path_radius_larg * 2 * (sob_zig / 100)) / 2
        )
        all_new_zigzags = np.zeros_like(macro_areas_weaved)
        with Timer("   Finding outer voids"):
            all_internal_imgs = np.zeros_like(isl_img)
            for int_isl in self.internal_islands:
                all_internal_imgs = it.sum_imgs([all_internal_imgs, int_isl.img])
            o_bridges_origins = np.zeros_like(isl_img)
            for bridge in bridge_regions:
                o_bridges_origins = it.sum_imgs([o_bridges_origins, bridge.origin])
            separated_fail_imgs = find_internal_fails(
                all_internal_imgs,
                macro_areas_weaved,
                path_radius_larg,
                path_radius_nosuperposition,
                sob_in,
                sob_out,
                isl_img,
                o_bridges_origins,
            )
            connected_fails, interface_lines = connect_fails_to_zigzags(
                macro_areas_weaved,
                separated_fail_imgs,
                path_radius_larg,
                sob_in,
                sob_out,
                sob_i_weav,
                isl_img,
                path_radius_nosuperposition,
                connected_fails_inner=connected_fails_inner,
                older_zigzag=old_zigzag,
            )
            new_zigzag = copy.deepcopy(macro_areas_weaved)
            for fail, interface_line in zip(connected_fails, interface_lines):
                try:
                    _, _, num = it.divide_by_connected(interface_line)
                    if num == 1:
                        weaves = internal_weaving_cut(
                            interface_line,
                            path_radius_larg,
                            fail,
                            sob_i_weav,
                        )
                    # else:
                    #     weaves = just_extend_weave(
                    #         interface_line,
                    #         path_radius_larg,
                    #         fail,
                    #         sob_i_weav,
                    #     )
                except Exception:
                    print("Weaving failed")
                    continue
                # new_zigzag = it.image_subtract(new_zigzag, interface_line)
                new_zigzag = it.image_subtract(new_zigzag, fail)
                candidates = []
                for weave in weaves:
                    candidates.append(it.sum_imgs([new_zigzag, weave]).astype(bool))
                if candidates:
                    candidate_ends = [
                        np.sum(mt.hitmiss_ends_v2(sk._iterative_prune(candidate, 1)))
                        for candidate in candidates
                    ]
                    new_zigzag = candidates[int(np.argmin(candidate_ends))]
            all_new_zigzags = it.sum_imgs([all_new_zigzags, new_zigzag])
        self.all_zigzags = all_new_zigzags
        separated_new_zigzags, _, num = it.divide_by_connected(all_new_zigzags)
        for int_isl in self.internal_islands:
            for region in int_isl.l_regions + int_isl.w_regions:
                if route_b_flag:
                    correspondence_b = [
                        np.sum(np.logical_and(region.get_no_w_route_b(), new_zig))
                        for new_zig in separated_new_zigzags
                    ]
                    region.route_b = separated_new_zigzags[np.argmax(correspondence_b)]
                    region.trail_b = mt.dilation(
                        region.route_b, kernel_size=path_radius_larg
                    )
                else:
                    correspondence = [
                        np.sum(np.logical_and(region.get_no_w_route(), new_zig))
                        for new_zig in separated_new_zigzags
                    ]
                    region.route = separated_new_zigzags[np.argmax(correspondence)]
                    region.trail = mt.dilation(
                        region.route, kernel_size=path_radius_larg
                    )
        return all_new_zigzags

    def connect_island_zigzags(self, path_radius_larg, mask_full_larg, base_frame):
        interfaces, centers, interface_types = path_tools.find_points_of_contact(
            list(self.zigzags_mst.edges),
            path_radius_larg,
            mask_full_larg,
            self.regions,
        )
        unified_zigzags = path_tools.draw_the_links(
            self,
            self.zigzags_mst,
            base_frame,
            interfaces,
            centers,
            path_radius_larg,
        )
        macro_area_list, _, _ = it.divide_by_connected(unified_zigzags)
        self.all_zigzags = unified_zigzags
        self.internal_islands = macro_area_list
        return

    def divide_internal_islands(self, rest_of_picture_f3):
        sub_regions: List[Sub_island] = []
        subregion_imgs, labeled, num = it.divide_by_connected(rest_of_picture_f3)
        for i, sr in enumerate(subregion_imgs):
            sub_regions.append(Sub_island(i, sr))
        self.internal_islands = sub_regions
        return

    def make_graph(self, zigzags_bridges, base_frame):
        self.zigzags_graph, self.pos_zigzag_nodes = (
            path_tools.make_regions_graph_by_routes(
                self.regions, zigzags_bridges, base_frame
            )
        )
        self.zigzags_mst, zigzags_mst_sequence = path_tools.regions_mst(
            self.zigzags_graph
        )
        return

    def make_routes_wv(
        self,
        base_frame,
        path_radius,
        sob_in,
        sob_out,
        sob_weaving,
        style,
        folders: System_Paths,
    ):
        for int_island in self.internal_islands:
            int_island.center = pt.points_center(
                pt.contour_to_list(mt.detect_contours(int_island.img))
            )
            for region in int_island.w_regions:
                new_zigzag_a, new_zigzag_b = make_weaving_wide_route(
                    region,
                    path_radius,
                    sob_in,
                    sob_out,
                    sob_weaving,
                    region.img,
                    int_island.img,
                )
                region.route = new_zigzag_a
                region.no_w_route = copy.deepcopy(new_zigzag_a)
                region.no_w_route_b = copy.deepcopy(new_zigzag_b)
                region.trail = mt.dilation(
                    region.route.astype(np.uint8), kernel_size=path_radius
                )
                region.endpoints = pt.img_to_points(mt.hitmiss_ends_v2(new_zigzag_a))
                region.route_b = new_zigzag_b
                region.trail_b = mt.dilation(
                    region.route_b.astype(np.uint8), kernel_size=path_radius
                )
                region.endpoints_b = pt.img_to_points(mt.hitmiss_ends_v2(new_zigzag_b))
        # aaaa = np.zeros(base_frame)
        # for r in self.internal_islands:
        #     aaaa = it.sum_imgs(
        #         [aaaa] + [x.route for x in r.l_regions] + [x.route for x in r.w_regions]
        #     )
        # it.sum_imgs_colored([x.route for x in self.regions])

        # aaaaa = mt.dilation(aaaa.astype(np.uint8), kernel_size=path_radius)
        # aaaaa = it.sum_imgs_colored(
        #     [aaaaa, aaaa] + [x.img for x in self.internal_islands]
        # )
        return

    def make_routes_z(
        self, base_frame, path_radius, sob_in, sob_out, sob_zig, style, rest_of_picture
    ):
        for int_island in self.internal_islands:
            int_island.center = pt.points_center(
                pt.contour_to_list(mt.detect_contours(int_island.img))
            )
            for l_region in int_island.l_regions:
                zig_options = []
                superposition_area = diferential_superposition(
                    l_region.img.astype(np.uint8),
                    path_radius,
                    sob_in,
                    sob_out,
                    rest_of_picture.astype(np.uint8),
                )
                eroded = mt.opening(
                    mt.erosion(
                        superposition_area.astype(np.uint8),
                        kernel_size=path_radius,
                    ),
                    # kernel_size=path_radius,
                    kernel_size=4,
                )
                if it.divide_by_connected(eroded)[2] > 1:
                    eliminated_area = it.image_subtract(
                        superposition_area,
                        mt.dilation(eroded, kernel_size=path_radius),
                    )
                    ma_superposition = sk.medial_axis(superposition_area, path_radius)
                    medial_connection = np.logical_and(
                        ma_superposition, eliminated_area
                    )
                    n_eroded = np.logical_or(eroded, ma_superposition)
                    eroded = mt.closing(
                        n_eroded.astype(np.uint8), kernel_size=path_radius
                    )
                    # _, internal_border_img = mt.detect_contours(
                    #                 eroded, return_img=True, only_external=True
                    #             )
                try:
                    (
                        lines,
                        n_lines,
                        internal_border_img,
                        contours,
                    ) = cut_in_lines(
                        eroded,
                        path_radius,
                        sob_zig,
                        spacer=2,
                    )
                    filled = it.fill_internal_area(
                        internal_border_img.astype(np.uint8),
                        np.ones_like(internal_border_img),
                        True,
                    )
                    opened = mt.opening(filled, kernel_size=path_radius)
                    lines = np.logical_and(lines, filled)

                    path_radius_nosuperposition = round(
                        (path_radius * 2 * (sob_zig / 100)) / 2
                    )
                    mask = morphology.disk(path_radius_nosuperposition)
                    mask_line = np.zeros_like(mask)
                    mask_line[:, int(np.round(mask_line.shape[0] / 2))] = 1
                    high_border = mt.dilation(internal_border_img, kernel_img=mask_line)
                    separated_lines, _, _ = it.divide_by_connected(lines)
                    new_lines = np.zeros_like(lines)
                    for line in separated_lines:
                        line_pts_count = np.sum(line)
                        high_check = it.sum_imgs([high_border, line])
                        check_count = np.sum(high_check == 2)
                        excess = 100 * check_count / line_pts_count
                        if excess < 30:
                            new_lines = it.sum_imgs([new_lines, line])
                    if style == 0:  # Fermat style
                        with Timer(
                            "   Creating the three possible options for FERMAT:"
                        ):
                            if np.sum(opened) > 0:
                                [new_zigzag_a, new_zigzag_b] = (
                                    zig_zag_two_options_fermat(
                                        internal_border_img,
                                        new_lines,
                                        n_lines,
                                        path_radius,
                                        contours,
                                        base_frame,
                                        False,
                                    )
                                )
                                [new_zigzag_d, new_zigzag_e] = (
                                    zig_zag_two_options_fermat(
                                        internal_border_img,
                                        new_lines,
                                        n_lines,
                                        path_radius,
                                        contours,
                                        base_frame,
                                        True,
                                    )
                                )
                                zig_options.append(new_zigzag_a)
                                zig_options.append(new_zigzag_b)
                                zig_options.append(new_zigzag_d)
                                zig_options.append(new_zigzag_e)
                    elif style == 1:  # Simple style
                        with Timer(
                            "   Creating the three possible options for SIMPLE ZIGZAG:"
                        ):
                            if np.sum(opened) > 0:
                                [new_zigzag_a, new_zigzag_b] = (
                                    zig_zag_two_options_simple(
                                        internal_border_img,
                                        new_lines,
                                        n_lines,
                                        contours,
                                        path_radius,
                                        base_frame,
                                        False,
                                    )
                                )
                                [new_zigzag_d, new_zigzag_e] = (
                                    zig_zag_two_options_simple(
                                        internal_border_img,
                                        new_lines,
                                        n_lines,
                                        contours,
                                        path_radius,
                                        base_frame,
                                        True,
                                    )
                                )
                except:
                    new_zigzag_a = np.zeros(base_frame)
                    new_zigzag_b = np.zeros(base_frame)
                    new_zigzag_d = np.zeros(base_frame)
                    new_zigzag_e = np.zeros(base_frame)
                zig_options.append(new_zigzag_a)
                zig_options.append(new_zigzag_b)
                zig_options.append(new_zigzag_d)
                zig_options.append(new_zigzag_e)
                [new_zigzag_c] = zig_zag_third_option(
                    superposition_area,
                    path_radius,
                )
                zig_options.append(new_zigzag_c)
                contour_img = it.points_to_img(pt.contour_to_list(contours),  np.zeros_like(lines))
                lines_limitrofes = it.image_subtract(contour_img, mt.dilation(lines, kernel_size=path_radius-1))
                with Timer("   Calculating best route:"):
                    zig_fills = [
                        np.zeros_like(zig_options) for i in range(len(zig_options))
                    ]
                    for i, zig in enumerate(zig_options):
                        n_conneted = it.divide_by_connected(zig)[2]
                        if n_conneted == 1:
                            closed_zig = mt.opening(
                                it.fill_internal_area(
                                    zig.astype(np.uint8), np.ones_like(zig), True
                                ),
                                kernel_size=1,
                            )
                            if (
                                not (np.sum(closed_zig) > 0)
                                or i == len(zig_options) - 1
                            ):
                                zig_fills[i] = mt.dilation(
                                    zig.astype(np.uint8), kernel_size=1
                                )
                    zig_sums = [np.sum(x) for x in zig_fills]
                    new_zigzag = zig_options[np.argmax(zig_sums)]
                    new_zigzag = np.logical_or(lines_limitrofes, new_zigzag)
                    new_trail = mt.dilation(
                        new_zigzag.astype(np.uint8), kernel_size=path_radius
                    )
                l_region.route = new_zigzag
                ends_n = len(pt.img_to_points(mt.hitmiss_ends_v2(new_zigzag)))
                if ends_n > 2:
                    new_zigzag = sk.medial_axis(new_zigzag, path_radius)
                    new_zigzag, _, _ = sk.prune(
                        new_zigzag, path_radius, iterative_prune=4
                    )
                    l_region.route = new_zigzag
                if np.argmax(zig_sums) == 0:
                    l_region.route_b = np.logical_or(lines_limitrofes, zig_options[1])
                elif np.argmax(zig_sums) == 1:
                    l_region.route_b = np.logical_or(lines_limitrofes, zig_options[0])
                elif np.argmax(zig_sums) == 2:
                    l_region.route_b = np.logical_or(lines_limitrofes, zig_options[3])
                elif np.argmax(zig_sums) == 3:
                    l_region.route_b = np.logical_or(lines_limitrofes, zig_options[2])
                elif np.argmax(zig_sums) == 4:
                    l_region.route_b = copy.deepcopy(l_region.route)
                ends_n = len(pt.img_to_points(mt.hitmiss_ends_v2(l_region.route_b)))
                if ends_n > 2:
                    new_zigzag_b = sk.medial_axis(l_region.route_b, path_radius)
                    new_zigzag_b, _, _ = sk.prune(
                        new_zigzag_b, path_radius, iterative_prune=4
                    )
                    l_region.route_b = new_zigzag_b
                    ends_n = len(pt.img_to_points(mt.hitmiss_ends_v2(new_zigzag_b)))
                l_region.no_w_route = copy.deepcopy(l_region.route)
                l_region.no_w_route_b = copy.deepcopy(l_region.route_b)
                l_region.trail = new_trail
                l_region.trail_b = mt.dilation(
                    l_region.route_b.astype(np.uint8), kernel_size=path_radius
                )
        return


def border_cut(contours, lines, points, n_lines, base_frame, zag_zig=0):
    fila = pt.contour_to_list(contours)
    rotations = fila.index(points[0])
    fila = fila[rotations:] + fila[:rotations]  # garante que a fila começa pelo ponto A
    borda_cortada = np.zeros(base_frame)
    borda_normal = np.zeros(base_frame)
    counter = 0
    counter_pixels = 0
    last_y_change = 0
    for i in np.arange(0, len(fila)):
        borda_normal[fila[i][0]][fila[i][1]] = 1
        counter_pixels += 1
        y = fila[i][0]
        x = fila[i][1]
        pixel_lines = lines[y][x]
        ca = [y, x] == points[0]
        cb = [y, x] == points[1]
        cc = [y, x] == points[2]
        cd = [y, x] == points[3]
        ce = pixel_lines == 1
        cf = y != last_y_change
        cg = n_lines % 2
        if zag_zig:
            if cg:
                if (ca or cb or cd or ce) and cf:
                    counter += 1
                    last_y_change = y
            else:
                if (ca or cc or cd or ce) and cf:
                    counter += 1
                    last_y_change = y
        else:
            if cg:
                if (cc or ce) and cf:
                    counter += 1
                    last_y_change = y
            else:
                if (cb or ce) and cf:
                    counter += 1
                    last_y_change = y
        if counter % 2 != 0:
            borda_cortada[fila[i][0]][fila[i][1]] = 1
    return borda_cortada


def clean_zigzag_over_extrusion(contours_img, new_path_radius, base_frame):
    square_mask = getStructuringElement(
        MORPH_RECT, (int(new_path_radius * 2 - 2), int(new_path_radius * 2 - 2))
    )
    no_failure = mt.gradient(contours_img, kernel_img=square_mask)
    no_failure_axis_img = sk.medial_axis(no_failure, new_path_radius)
    no_failure_axis_path, no_failure_axis_path_img = mt.detect_contours(
        no_failure_axis_img, return_img=True, only_external=True
    )
    path_candidates, _, _ = it.divide_by_connected(no_failure_axis_path_img)
    path = path_candidates[0]
    return path


def cut_in_lines(img, path_radius, zig_sobrep, spacer=4):
    zig_path_radius = np.round(path_radius * ((100 - zig_sobrep) / 100))
    considered = np.where(img != 0)
    top = np.min(considered[0])
    bottom = np.max(considered[0])
    contours, internal_border_img = mt.detect_contours(
        img, return_img=True, only_external=True
    )
    border_coords = np.where(internal_border_img != 0)
    new_y = np.min(border_coords[0])
    y_list = []
    while new_y < bottom - zig_path_radius * 1.6:
        y_list.append(new_y)
        new_y += spacer * zig_path_radius
    lines = np.zeros_like(img)
    y_list = list(map(lambda a: int(round(a)), y_list))
    n_lines = len(y_list)
    if len(y_list) > 2:
        y_list.pop(0)
        y_list.pop(-1)
    for y in y_list:
        line = internal_border_img[y, :]
        if line.any():
            min_x = np.min(np.where(line != 0)[0])
            max_x = np.max(np.where(line != 0)[0])
            for x in np.arange(0, len(line)):
                if min_x <= x <= max_x:
                    lines[y][x] = 1
    _, labels, _ = it.divide_by_connected(lines)
    labels = mt.dilation(labels, kernel_size=path_radius)
    return lines, n_lines, internal_border_img, contours


# def just_extend_weave(interface_line, path_radius_larg, fail, i_weav_sob):
#     return


def divide_in_pairs(interface_line, path_distance):
    line_points = pt.img_to_points(mt.hitmiss_ends_v2(interface_line))
    [origin_point, end_point] = line_points
    n_origens = 0
    adjust = 0
    pontos_org = path_tools.line_img_to_freeman_chain(interface_line, origin_point)
    if pt.distance_pts(pontos_org[0], pontos_org[1]) > 3:
        pontos_org.reverse()
        pontos_org = [pontos_org[-1]] + pontos_org[:-1]
    counter_tries = 0
    counter_tries_2 = 0
    while n_origens % 2 == 1 or n_origens == 0 or counter_tries < 5:
        origens_pontos = [pontos_org[0]]
        division_distance = int(np.round(path_distance - adjust))
        copied_origin = interface_line.copy()
        counter_tries += 1
        while np.sum(copied_origin.astype(np.uint8)) > 0 or counter_tries_2 < 5:
            canvas = np.zeros_like(interface_line, np.uint8)
            centro = origens_pontos[-1]
            area_distance = it.draw_circle(canvas, (centro), division_distance)
            candidates = np.logical_and(area_distance, copied_origin)
            candidates = pt.x_y_para_pontos(np.nonzero(candidates))
            if candidates:
                new_point = pt.most_distant_from(origens_pontos[-1], candidates)
                dist = pt.distance_pts(new_point, origens_pontos[-1])
                dist_from_end = pt.distance_pts(new_point, end_point)
                if (
                    dist > (3 * division_distance) / 4
                    and dist_from_end >= division_distance
                ):
                    origens_pontos.append(new_point)
                    copied_origin = np.logical_and(
                        copied_origin, np.logical_not(area_distance)
                    )
                else:
                    origens_pontos.append(end_point)
                    copied_origin = np.zeros_like(interface_line, np.uint8)
                    break
                counter_tries_2 += 1
        n_origens = len(origens_pontos)
        adjust += 1
    return origens_pontos, line_points


def internal_weaving_cut(interface_line, path_radius_larg, fail, i_weav_sob):
    path_distance = 2 * path_radius_larg - (2 * path_radius_larg * (i_weav_sob / 100))
    div_points, line_points = divide_in_pairs(interface_line, path_distance)
    div_points_img = it.points_to_img(div_points, np.zeros_like(fail))
    div_lines = np.zeros_like(fail)
    crossings = []
    extreme_points = [[], [], [], []]
    last_iter = len(div_points) - 1
    for i, div in enumerate(div_points):
        thisdiv = np.zeros_like(fail)
        thisdiv[:, div[1]] = 1
        thisdiv = np.logical_and(thisdiv, fail)
        div_lines = np.logical_or(div_lines, thisdiv)
        div_extremes_img = mt.hitmiss_ends_v2(thisdiv)
        crossings_pts = pt.img_to_points(div_extremes_img)
        crossings_pts_corrected = [
            div,
            pt.most_distant_from(div, crossings_pts),
        ]
        crossings_pts_img = it.points_to_img(
            crossings_pts_corrected, np.zeros_like(fail)
        )
        if i == 0:
            # div_min = div[1]
            # if len(list(filter(lambda x: x in line_points, crossings_pts))) > 0:
            # extreme_points[0] = list(
            #     filter(lambda x: x in line_points, crossings_pts)
            # )[0]
            # # extreme_points[3] = list(filter(lambda x: not (x in line_points), crossings_pts))[0]
            # extreme_points[3] = pt.most_distant_from(
            #     extreme_points[0], crossings_pts
            # )
            extreme_points[0], extreme_points[3] = crossings_pts_corrected
            # else:
            #     break
        elif i == last_iter:
            # div_max = div[1]
            # fail_inside_divs = fail.copy()
            # fail_inside_divs[:, :div_min] = 0
            # fail_inside_divs[:, (div_max + 1) :] = 0
            # if np.sum(fail_inside_divs) == 0:
            #     fail_inside_divs = fail.copy()
            #     fail_inside_divs[:, :div_max] = 0
            #     fail_inside_divs[:, (div_min + 1) :] = 0
            # if len(list(filter(lambda x: x in line_points, crossings_pts))) > 0:
            #     extreme_points[1] = list(
            #         filter(lambda x: x in line_points, crossings_pts)
            #     )[0]
            #     # extreme_points[2] = list(filter(lambda x: not (x in line_points), crossings_pts))[0]
            #     extreme_points[2] = pt.most_distant_from(
            #         extreme_points[1], crossings_pts
            #     )
            # else:
            #     last_point = list(
            #         filter(lambda x: not (x in extreme_points), line_points)
            #     )[0]
            #     fail_ctr, fail_contour_img = mt.detect_contours(
            #         fail_inside_divs, return_img=True, only_external=True
            #     )
            #     ctr_list = pt.contour_to_list(fail_ctr)
            #     if last_point not in ctr_list:
            #         included_interface = pt.img_to_points(
            #             np.logical_and(fail_contour_img, interface_line)
            #         )
            #         last_point, _ = pt.closest_point(last_point, included_interface)
            #     extreme_points[1] = last_point
            #     extreme_points[2] = extreme_points[1]
            extreme_points[1], extreme_points[2] = crossings_pts_corrected
        else:
            crossings = crossings + crossings_pts_corrected

    crossings_pts_img = it.points_to_img(crossings, np.zeros_like(fail))
    extreme_points_img = it.points_to_img(extreme_points, np.zeros_like(fail))
    # polygon = path_tools.organize_points_cw(points_for_hull, points_for_hull[20])
    pares = crossings[::2]  # p0, p2, p4
    impares_inversos = crossings[1::2][::-1]  # p5, p3, p1
    polygon = (
        [extreme_points[3], extreme_points[0]]
        + pares
        + [extreme_points[1], extreme_points[2]]
        + impares_inversos
    )
    polygon_img = it.draw_polyline(np.zeros_like(fail), polygon, closed=True)
    polygon_mask = it.fill_internal_area(polygon_img, np.ones_like(polygon_img))

    fail_inside_divs = np.logical_and(fail, polygon_mask)
    div_lines = np.logical_and(div_lines, polygon_mask)
    aaa = it.sum_imgs(
        [
            fail,
            interface_line,
            crossings_pts_img,
            extreme_points_img * 2,
            fail_inside_divs,
        ]
    )

    new_zigzags = []
    ends_distances = []
    new_zigzag = np.zeros_like(interface_line)
    # if not ([] in extreme_points):
    all_bordacortada_medicao = []
    fail_ctr, fail_contour_img = mt.detect_contours(
        fail_inside_divs, return_img=True, only_external=True
    )
    fail_ctr = pt.contour_to_list(fail_ctr)
    # if extreme_points[0] in crossings:
    #     crossings.remove(extreme_points[0])
    # if extreme_points[1] in crossings:
    #     crossings.remove(extreme_points[1])
    # if extreme_points[2] in crossings:
    #     crossings.remove(extreme_points[2])
    # if extreme_points[3] in crossings:
    #     crossings.remove(extreme_points[3])
    for zig_zag_zag_zig in [0, 1]:
        bordacortada = internal_oscilatory_cut(
            fail_ctr, crossings, extreme_points, zig_zag_zag_zig, fail
        )
        zigzag_candidate = np.logical_or(bordacortada, div_lines)
        _, _, n = it.divide_by_connected(zigzag_candidate)
        if n > 1:
            extreme_points = [
                extreme_points[0],
                extreme_points[2],
                extreme_points[1],
                extreme_points[3],
            ]
            print("Corrected sequence: C and B inverted")
            bordacortada = internal_oscilatory_cut(
                fail_ctr, crossings, extreme_points, zig_zag_zag_zig, fail
            )
            zigzag_candidate = np.logical_or(bordacortada, div_lines)
        ends = mt.hitmiss_ends_v2(zigzag_candidate)
        aaaaaa = it.sum_imgs([ends, interface_line])
        aaaaaa_ends = mt.hitmiss_ends_v2(aaaaaa)
        # if np.sum(aaaaaa >= 2) > 0:
        new_zigzags.append(zigzag_candidate)
        # sums = [np.sum(x) for x in new_zigzags]
        # new_zigzag = np.add(new_zigzag, new_zigzags[np.argmax(sums)])

        # invertida = it.image_subtract(fail_contour_img, bordacortada)
        # zigzag_candidate = np.logical_or(invertida, div_lines)
        # ends = mt.hitmiss_ends_v2(zigzag_candidate)
        # aaaaaa = it.sum_imgs([ends, interface_line])
    # else:
    #     print("Extreme points not found")
    [a, aa] = new_zigzags
    aaa = it.sum_imgs(
        [
            fail,
            interface_line,
            crossings_pts_img,
            extreme_points_img * 2,
            fail_inside_divs,
            a,
        ]
    )
    aaaa = it.sum_imgs(
        [
            fail,
            interface_line,
            crossings_pts_img,
            extreme_points_img * 2,
            fail_inside_divs,
            aa,
        ]
    )
    return new_zigzags


def chamfer_smaller_corners(
    original_border, eroded_border, origin, region_img, path_radius
):
    o_border = original_border.copy()
    e_border = eroded_border.copy()
    e_border = it.fill_internal_area(e_border.astype(np.uint8), np.ones_like(e_border))
    e_border = mt.opening(e_border, kernel_size=1)
    e_border = mt.detect_contours(e_border, return_img=True)[1]
    o_border = sk._iterative_prune(o_border, 5)
    e_border = sk._iterative_prune(e_border, 5)
    e_border = path_tools.one_pixel_wide(e_border)
    orig_bord_seq = path_tools.img_to_chain(o_border)
    # limpa se houver contornos extras
    if len(orig_bord_seq) < 4 and len(orig_bord_seq) > 0:
        lens = [len(x) for x in orig_bord_seq]
        orig_bord_seq = orig_bord_seq[lens.index(max(lens))]
    pontas_a = path_tools.find_curvature_pts(orig_bord_seq, ang=30, radius=5)
    pontas, pontas_merged = pt.merge_close_points(
        pontas_a,
        path_radius,
        sequential=False,
        max_iterations=100,
        keep_count=False,
    )
    # se achar, remove areas proximas as pontas, e depois costura de volta
    if len(pontas) > 0:
        pontas_img = mt.dilation(
            it.points_to_img(pontas, np.zeros_like(region_img)), kernel_size=3
        )
        detected_area_spikes = it.sum_imgs(
            [mt.dilation(origin, kernel_size=path_radius), pontas_img]
        )
        dist_map = distance_transform_edt(region_img)
        norm_dist_map = dist_map / path_radius
        norm_MAT = norm_dist_map * origin
        minimal_areas = np.logical_and(0 < norm_MAT, norm_MAT <= 1)
        labeled_minimals, _, _ = it.divide_by_connected(minimal_areas)
        spikes_exclusion = np.zeros_like(region_img)
        chamfered_border = e_border.copy()
        cutted_corners = np.zeros_like(region_img)
        for mini in labeled_minimals:
            if np.sum(np.logical_and(detected_area_spikes == 2, mini)) > 0:
                spikes_exclusion = mt.dilation(mini, kernel_size=path_radius)
                # ja corta essa ponta
                chamfered_border = it.image_subtract(chamfered_border, spikes_exclusion)
                if np.sum(chamfered_border) > 0:
                    chamfered_border = it.take_the_bigger_area(chamfered_border)
                    cutted_corners = np.logical_or(cutted_corners, mini)
                    # e ja costura de volta
                    ends_depois_de_aparar = mt.hitmiss_ends_v2(chamfered_border)
                    ends_depois_de_aparar_pts = pt.img_to_points(ends_depois_de_aparar)
                    if len(ends_depois_de_aparar_pts) > 2:
                        ends_depois_de_aparar_pts = pt.closest_points(
                            ends_depois_de_aparar_pts
                        )
                    chamfered_border = np.logical_or(
                        chamfered_border,
                        it.draw_polyline(
                            np.zeros_like(region_img),
                            ends_depois_de_aparar_pts,
                            False,
                        ),
                    )
                    chamfered_border = it.take_the_bigger_area(chamfered_border)
                else:
                    return [], []
    return chamfered_border, cutted_corners


def decompose_pol_cont_by_corners(
    lines_do_limite, min_distance=3, threshold_rel=0.02, return_points=False
):
    pontos = path_tools.img_to_chain(lines_do_limite, minimal_seq=8)[0]
    harris_pts = corner_peaks(
        corner_harris(lines_do_limite),
        min_distance=min_distance,
        threshold_rel=threshold_rel,
    )
    harris_pts = [list(x) for x in harris_pts]
    pontos_corrigidos = []
    for point in harris_pts:
        if not (point in pontos):
            pnt, _ = pt.closest_point(point, pontos)
            pontos_corrigidos.append(pnt)
        else:
            pontos_corrigidos.append(point)
    pontos_curvatura = pontos_corrigidos
    pontos = path_tools.set_first_pt_in_seq(pontos, pontos_curvatura[0])
    labeled_segments_img = path_tools.colorbyevent(
        pontos, pontos_curvatura, np.zeros_like(lines_do_limite)
    )
    segments_n = max(np.unique(labeled_segments_img))
    segments = []
    for labl in np.add(list(range(segments_n)), 1):
        segment = np.zeros_like(lines_do_limite)
        segment[labeled_segments_img == labl] = 1
        segments.append(segment)
    if return_points:
        return segments, labeled_segments_img, pontos_curvatura
    return segments, labeled_segments_img


def quadrilateralize_segmented_contour(all_segments, origin, path_radius, counter=0):
    possible_c1_c2 = np.zeros_like(origin)
    possible_opening = np.zeros_like(origin)
    # ends_origin = mt.hitmiss_ends_v2(origin)
    for segment in all_segments:
        # bbbbbb = it.sum_imgs([segment, mt.dilation(origin, kernel_size=2)])
        if np.logical_and(segment, mt.dilation(origin, kernel_size=1)).any():
            possible_opening = np.logical_or(possible_opening, segment)
        else:
            possible_c1_c2 = np.logical_or(possible_c1_c2, segment)
    # o que não é abertura é beirada: c1 e c2
    possible_c1_c2 = it.image_subtract(possible_c1_c2, possible_opening)
    try:
        bbbbbb = it.sum_imgs(all_segments + [mt.dilation(origin, kernel_size=2)])
        [line_ci1, line_ci2], _, _ = it.divide_by_connected(possible_c1_c2)
        # limitadores_de_ponta = np.zeros_like(region.img
        # o resto são as aberturas
        [closing_tip_1, closing_tip_2], _, _ = it.divide_by_connected(possible_opening)
        internal_pol = it.fill_internal_area(
            it.sum_imgs([line_ci1, line_ci2, closing_tip_1, closing_tip_2]) > 0,
            np.ones_like(origin),
        )
    except:
        pol = it.sum_imgs(all_segments)
        pol = it.fill_internal_area(pol, np.ones_like(pol))
        new_pol = mt.opening(pol, kernel_size=round(path_radius / 2))
        new_origin = sk.medial_axis(new_pol, 10)
        new_origin = sk._iterative_prune(new_origin, counter)
        newer_origin = sk.extend_origins_perpendicular_to_border(
            pol, new_origin, path_radius
        )
        counter += 1
        bbbbbb = it.sum_imgs(all_segments + [mt.dilation(origin, kernel_size=2)])
        line_ci1, line_ci2, closing_tip_1, closing_tip_2, internal_pol = (
            quadrilateralize_segmented_contour(
                all_segments, newer_origin, path_radius, counter=counter
            )
        )
    return line_ci1, line_ci2, closing_tip_1, closing_tip_2, internal_pol


def make_weaving_wide_route(
    region: ZigZag,
    path_radius,
    sob_inwards,
    sob_out,
    sob_weaving,
    rest_of_picture,
    internal_channel_regions,
):
    origin = region.origin
    _, _, n = it.divide_by_connected(origin)
    if n > 1:
        origin = it.take_the_bigger_area(origin)
    _, original_border = mt.detect_contours(
        region.img, return_img=True, only_external=True
    )
    origin = sk.extend_origins_perpendicular_to_border(region.img, origin, path_radius)
    # eroded = mt.erosion(region.img, kernel_size=path_radius)
    try:
        (
            line_ci1,
            line_ci2,
            closing_tip_1,
            closing_tip_2,
            internal_pol,
            cutted_corners,
            total_sobreposition,
            eroded,
        ) = chamfer_corners_channels(
            region.img,
            path_radius,
            sob_inwards,
            sob_out,
            original_border,
            origin,
            rest_of_picture,
            internal_channel_regions,
        )
        nova_origin = np.logical_and(origin, internal_pol)
        limitadores_de_ponta = it.sum_imgs([closing_tip_1, closing_tip_2])

        pts_trns_origin = equidistant_in_seq(nova_origin, path_radius, sob_weaving)
        ends_line_ci1 = pt.img_to_points(mt.hitmiss_ends_v2(line_ci1))
        pts_trns_ci1 = equidistant_by_proximity(
            line_ci1, pts_trns_origin, path_radius, sob_weaving
        )
        ends_line_ci2 = pt.img_to_points(mt.hitmiss_ends_v2(line_ci2))
        pts_trns_ci2 = equidistant_by_proximity(
            line_ci2, pts_trns_origin, path_radius, sob_weaving
        )
        minimum_distance = path_radius * ((sob_weaving) / 100)
        ci1_merged, ci1_repeated = pt.merge_close_points(
            pts_trns_ci1, minimum_distance, sequential=True
        )
        ci2_merged, ci2_repeated = pt.merge_close_points(
            pts_trns_ci2, minimum_distance, sequential=True
        )

        lines_transversais = np.zeros_like(region.img)
        lines_limitrofes = np.zeros_like(region.img)
        for i, point in enumerate(pts_trns_origin):
            if i == 0 or i == len(pts_trns_origin) - 1:
                thisline = it.draw_polyline(
                    lines_limitrofes,
                    [ci1_merged[i], pts_trns_origin[i], ci1_merged[i]],
                    False,
                )
                # if not (np.logical_and(thisline, limitadores_de_ponta).any()):
                lines_limitrofes = np.logical_or(lines_limitrofes, thisline)
            else:
                thisline = it.draw_polyline(
                    lines_transversais,
                    [pts_trns_ci1[i], pts_trns_origin[i], pts_trns_ci2[i]],
                    False,
                )
                lines_transversais = np.logical_or(lines_transversais, thisline)
        lines_limitrofes_separadas, _, _ = it.divide_by_connected(lines_limitrofes)
        new_contour, new_contour_img = mt.detect_contours(
            it.sum_imgs([lines_limitrofes, limitadores_de_ponta, line_ci1, line_ci2]),
            return_img=True,
            only_external=True,
        )
        new_contour = pt.contour_to_list(new_contour)
        organized_points = path_tools.organize_points_cw(ends_line_ci1 + ends_line_ci2)
        ia, _ = pt.closest_point(organized_points[0], ends_line_ci1)
        ib = [x for x in ends_line_ci1 if x != ia][0]
        ic, _ = pt.closest_point(organized_points[2], ends_line_ci2)
        id = [x for x in ends_line_ci2 if x != ic][0]
        extr_int_pts = [ia, ib, ic, id]
        new_contour = path_tools.set_first_pt_in_seq(new_contour, extr_int_pts[0])

        lines_transversais_v2 = np.zeros_like(region.img)
        lines_limitrofes_v2 = np.zeros_like(region.img)
        for i, point in enumerate(pts_trns_origin):
            if i == 0 or i == len(pts_trns_origin) - 1:
                thisline = it.draw_polyline(
                    lines_transversais_v2,
                    [
                        ci1_merged[i],
                        pts_trns_origin[i],
                        ci2_merged[i],
                    ],
                    False,
                )
                if not (np.logical_and(thisline, limitadores_de_ponta).any()):
                    lines_limitrofes_v2 = np.logical_or(lines_limitrofes_v2, thisline)
            else:
                thisline = it.draw_polyline(
                    lines_transversais_v2,
                    [
                        ci1_merged[i],
                        pts_trns_origin[i],
                        ci2_merged[i],
                    ],
                    False,
                )
                lines_transversais_v2 = np.logical_or(lines_transversais_v2, thisline)

        new_contourV2, new_contour_imgV2 = mt.detect_contours(
            it.sum_imgs(
                [lines_limitrofes_v2, limitadores_de_ponta, line_ci1, line_ci2]
            ),
            return_img=True,
            only_external=True,
        )
        new_contourV2 = pt.contour_to_list(new_contourV2)
        organized_pointsV2 = path_tools.organize_points_cw(
            ends_line_ci1 + ends_line_ci2
        )
        ia, _ = pt.closest_point(organized_pointsV2[0], ends_line_ci1)
        ib = [x for x in ends_line_ci1 if x != ia][0]
        ic, _ = pt.closest_point(organized_pointsV2[2], ends_line_ci2)
        id = [x for x in ends_line_ci2 if x != ic][0]
        extr_int_ptsV2 = [ia, ib, ic, id]
        new_contourV2 = path_tools.set_first_pt_in_seq(new_contourV2, extr_int_ptsV2[0])

        new_zigzag, new_zigzag_b = weaving_zigzag(
            new_contourV2,
            new_contour_imgV2,
            lines_transversais_v2,
            lines_limitrofes_v2,
            extr_int_ptsV2,
            repeated_points=ci1_repeated + ci2_repeated,
        )
        for line in lines_limitrofes_separadas:
            superposition = np.sum(np.logical_and(line, new_zigzag))
            if superposition < 4:
                new_zigzag = np.logical_or(new_zigzag, line)
        if np.sum(cutted_corners) > 0:
            separated, _, n = it.divide_by_connected(cutted_corners)
            ends = pt.img_to_points(mt.hitmiss_ends_v2(new_zigzag))
            for line in separated:
                separated_ends = pt.img_to_points(mt.hitmiss_ends_v2(line))
                dists = []
                closests = []
                for point in separated_ends:
                    closest_point_from_cutted, this_dist = pt.closest_point(point, ends)
                    closests.append(closest_point_from_cutted)
                    dists.append(this_dist)
                closest_point_from_cutted = closests[dists.index(min(dists))]
                closest_point_cutted = separated_ends[dists.index(min(dists))]
                link = it.draw_line(
                    np.zeros_like(new_zigzag),
                    closest_point_from_cutted,
                    closest_point_cutted,
                )
                new_zigzag = np.logical_or(new_zigzag, link)
            new_zigzag = np.logical_or(new_zigzag, cutted_corners)
        new_zigzag = sk.medial_axis(new_zigzag, 2)
        for line in lines_limitrofes_separadas:
            superposition = np.sum(np.logical_and(line, new_zigzag_b))
            if superposition < 4:
                new_zigzag_b = np.logical_or(new_zigzag_b, line)
        if np.sum(cutted_corners) > 0:
            separated, _, n = it.divide_by_connected(cutted_corners)
            ends = pt.img_to_points(mt.hitmiss_ends_v2(new_zigzag_b))
            for line in separated:
                separated_ends = pt.img_to_points(mt.hitmiss_ends_v2(line))
                closest_point_from_cutted = pt.closest_points(ends + separated_ends)
                link = it.draw_line(
                    np.zeros_like(new_zigzag),
                    closest_point_from_cutted[0],
                    closest_point_from_cutted[1],
                )
                new_zigzag_b = np.logical_or(new_zigzag_b, link)
            new_zigzag_b = np.logical_or(new_zigzag_b, cutted_corners)
        new_zigzag_b = np.logical_or(new_zigzag_b, cutted_corners)
        new_zigzag_b = sk.medial_axis(new_zigzag_b, 2)

        region.route = new_zigzag
        region.route_b = new_zigzag_b
        region.trail = mt.dilation(region.route, kernel_size=path_radius)
        region.trail_b = mt.dilation(region.route_b, kernel_size=path_radius)
    except:
        new_zigzag = origin.copy()
        new_zigzag_b = origin.copy()
        region.route = new_zigzag
        region.route_b = new_zigzag_b
        region.trail = mt.dilation(region.route, kernel_size=path_radius)
        region.trail_b = mt.dilation(region.route_b, kernel_size=path_radius)
    labeled_border = it.sum_imgs_colored([line_ci1, line_ci2, limitadores_de_ponta])
    labeled_border = it.reassign_disconnected_labels(labeled_border)
    _, labels, _ = it.divide_by_connected(lines_transversais)
    labels = mt.dilation(labels, kernel_size=path_radius)
    return new_zigzag, new_zigzag_b

    # aaaaa = it.sum_imgs_colored(
    #     [
    #         it.points_to_img(pts_trns_ci1, np.zeros_like(nova_origin)),
    #         it.points_to_img(pts_trns_ci2, np.zeros_like(nova_origin)),
    #     ]
    # )
    # aaaa = it.sum_imgs_colored(
    #     [
    #         it.points_to_img(ci1_merged, np.zeros_like(nova_origin)),
    #         it.points_to_img(ci2_merged, np.zeros_like(nova_origin)),
    #     ]
    # )
    # pts_trns_c1_real = equidistant_in_seq(line_ci1, path_radius, sob_inwards)
    # pts_trns_c2_real = equidistant_in_seq(line_ci2, path_radius, sob_inwards)
    # closes1 = pt.closest_points_in_a_list(pts_trns_origin, pts_trns_c1_real)
    # closes2 = pt.closest_points_in_a_list(pts_trns_origin, pts_trns_c2_real)

    # AQUI É IMPORTANTE, NAO JOGA FORAAAA
    # aaaaaaaa = it.sum_imgs(
    #     [total_sobreposition, eroded, mt.dilation(new_zigzag, kernel_size=path_radius)]
    # )
    # aa = it.sum_imgs(
    #     [
    #         region.route,
    #         it.points_to_img(
    #             pts_trns_ci1 + pts_trns_origin + pts_trns_ci2,
    #             np.zeros_like(region.img),
    #         )
    #         * 3,
    #         it.points_to_img(
    #             closes1 + closes2,
    #             np.zeros_like(region.img),
    #         )
    #         * 10,
    #     ]
    # )
    # aaaabab = mt.simulate_hight(new_zigzag, path_radius, 3, axis_ratio=1000)
    # aaaababa = mt.simulate_hight(new_zigzagV2, path_radius, 3, axis_ratio=1000)
    # aaaababb = it.sum_imgs([aaaabab, new_zigzag * 10])

    # faltantes = np.logical_and(
    #     eroded, np.logical_not(mt.dilation(new_zigzag, kernel_size=path_radius))
    # )
    # labels_faltantes, labels_faltantes_img, _ = it.divide_by_connected(faltantes)
    # centers_points = []
    # for f in labels_faltantes:
    #     center = pt.points_center(pt.img_to_points(f))
    #     centers_points.append(center)
    # centers_img = it.points_to_img(centers_points, np.zeros_like(region.img))

    # pontos_alvo = it.sum_imgs([new_zigzag, mt.dilation(centers_img, kernel_size=2)])
    # pontos_alvoB = it.sum_imgs([new_zigzag_b, mt.dilation(centers_img, kernel_size=2)])

    # pontos_alvo_dilated = it.sum_imgs(
    #     [
    #         mt.dilation(new_zigzag, kernel_size=path_radius),
    #         mt.dilation(centers_img, kernel_size=path_radius),
    #     ]
    # )
    # pontos_alvo_simulated = it.sum_imgs(
    #     [
    #         mt.simulate_hight(new_zigzag, path_radius, 3, axis_ratio=1000),
    #         mt.simulate_hight(
    #             mt.dilation(centers_img, kernel_size=3),
    #             path_radius,
    #             3,
    #             axis_ratio=1000,
    #         ),
    #         new_zigzag * 10,
    #     ]
    # )


def diferential_superposition(
    internal_pol,
    path_radius,
    sob_in,
    sob_out,
    internal_channel_regions,
    exclusion_areas=None,
):
    _, out_contours = mt.detect_contours(internal_channel_regions, return_img=True)
    # in_superposition = it.image_subtract(
    #     mt.detect_contours(internal_pol, return_img=True, only_external=True)[1],
    #     out_contours,
    # )
    out_superposition = (
        np.add(internal_pol, mt.dilation(out_contours, kernel_size=1)) == 2
    )
    in_superposition = it.image_subtract(
        mt.detect_contours(internal_pol, return_img=True, only_external=True)[1],
        out_superposition,
    )
    # differentiate the superposition of the internal and external channels based on their sob values
    # if sob_in >= sob_out:
    #     total_out_sobreposition = mt.dilation(
    #         out_superposition, kernel_size=round(path_radius * sob_out / 50)
    #     )
    #     in_superposition = it.image_subtract(in_superposition, total_out_sobreposition)
    #     total_in_sobreposition = mt.dilation(
    #         in_superposition, kernel_size=round(path_radius * sob_in / 100)
    #     )
    # else:
    total_in_sobreposition = mt.dilation(
        in_superposition, kernel_size=round(path_radius * sob_in / 100)
    )
    out_superposition = it.image_subtract(out_superposition, total_in_sobreposition)
    total_out_sobreposition = mt.dilation(
        out_superposition, kernel_size=round(path_radius * sob_out / 50)
    )
    total_sobreposition = (
        it.sum_imgs([total_in_sobreposition, total_out_sobreposition, internal_pol]) > 0
    )
    total_sobreposition = mt.closing(total_sobreposition, kernel_size=2 * path_radius)
    if exclusion_areas is not None and np.sum(exclusion_areas) > 0:
        exclusion_areas = sk.extend_origins_perpendicular_to_border(
            total_sobreposition, exclusion_areas, path_radius
        )
        total_sobreposition = it.image_subtract(total_sobreposition, exclusion_areas)
    return total_sobreposition


def chamfer_corners_channels(
    region_img,
    path_radius,
    sob_in,
    sob_out,
    original_border,
    origin,
    rest_of_picture,
    internal_channel_regions,
):
    line_ci1 = []
    line_ci2 = []
    closing_tip_1 = []
    closing_tip_2 = []
    internal_pol = []
    cutted_corners = []
    total_sobreposition = []
    eroded = []
    # corta as pontas menores que o path_radius
    chamfered_border, cutted_corners = chamfer_smaller_corners(
        original_border, original_border, origin, region_img, path_radius
    )
    # agora divide o poligono em segmentos baseados nos angulos
    all_segments_orig, labeled_segmented_orig = decompose_pol_cont_by_corners(
        chamfered_border
    )
    # hora de encontrar a quadrilateralização do nosso contorno:
    line_ci1, line_ci2, closing_tip_1, closing_tip_2, internal_pol = (
        quadrilateralize_segmented_contour(all_segments_orig, origin, path_radius)
    )
    labeled_quadrilateralization = it.sum_imgs_colored(
        [line_ci1, line_ci2, closing_tip_1, closing_tip_2]
    )
    total_sobreposition = diferential_superposition(
        internal_pol, path_radius, sob_in, sob_out, internal_channel_regions
    )
    # total_sobreposition = mt.closing(total_sobreposition, kernel_size=path_radius)
    eroded = mt.erosion(total_sobreposition, kernel_size=path_radius)
    # eroded = mt.opening(eroded, kernel_size=path_radius)
    # dilata para garantir sobreposicao depois erode para fazer as rotas do limite do offset
    # Evitando apagar as divisoes dentro da area
    internal_divisory = mt.blackhat(
        rest_of_picture,
        kernel_size=round(path_radius * sob_in / 100),
    )
    internal_divisory = mt.opening(internal_divisory, kernel_size=1)
    eroded = it.image_subtract(
        eroded,
        mt.dilation(
            internal_divisory,
            kernel_size=round(path_radius * sob_in / 100),
        ),
    )
    eroded = mt.opening(eroded, kernel_size=2)
    _, eroded_border = mt.detect_contours(eroded, return_img=True, only_external=True)
    # watershed para separar transferir a quadrilateralização para o contorno erodido
    A = np.zeros_like(origin)
    # distance_map = distance_transform_edt(total_sobreposition)
    markers = labeled_quadrilateralization
    # labels = watershed(-distance_map, markers, mask=total_sobreposition)
    labels = watershed(total_sobreposition, markers, mask=total_sobreposition)
    labeled_eroded = np.multiply(labels, eroded_border)
    line_ci1 = labeled_eroded == 1
    line_ci2 = labeled_eroded == 2
    closing_tip_1 = labeled_eroded == 3
    closing_tip_2 = labeled_eroded == 4
    if np.sum(closing_tip_1) == 0:
        forced_closing_1 = mt.dilation(markers == 3, kernel_size=path_radius + 2)
        closing_tip_1 = np.multiply(forced_closing_1, eroded_border) == 3
    if np.sum(closing_tip_2) == 0:
        forced_closing_2 = mt.dilation(markers == 4, kernel_size=path_radius + 2)
        closing_tip_2 = np.multiply(forced_closing_2, eroded_border) == 4
    internal_pol = it.fill_internal_area(
        it.sum_imgs([line_ci1, line_ci2, closing_tip_1, closing_tip_2]) > 0,
        np.ones_like(origin),
    )

    labeled_border = it.sum_imgs_colored(
        [
            line_ci1,
            line_ci2,
            closing_tip_1,
            closing_tip_2,
        ]
    )
    labeled_border = it.reassign_disconnected_labels(labeled_border)

    line_ci1 = labeled_border == 1
    line_ci2 = labeled_border == 2
    closing_tip_1 = labeled_border == 3
    closing_tip_2 = labeled_border == 4

    return (
        line_ci1,
        line_ci2,
        closing_tip_1,
        closing_tip_2,
        internal_pol,
        cutted_corners,
        total_sobreposition,
        eroded,
    )
    # else:
    #     total_sobreposition = mt.dilation(
    #         region.img, kernel_size=round(path_radius * sob_out / 50)
    #     )
    #     # Evitando apagar as divisoes dentro da area
    #     internal_divisory = mt.blackhat(
    #         rest_of_picture,
    #         kernel_size=round(path_radius * sob_out / 50),
    #     )
    #     eroded = mt.erosion(total_sobreposition, kernel_size=path_radius)
    #     internal_divisory = mt.opening(internal_divisory, kernel_size=1)
    #     internal_divisory_dilated = mt.dilation(
    #         internal_divisory,
    #         kernel_size=round(path_radius * sob_in / 100),
    #     )
    #     eroded = it.image_subtract(
    #         eroded,
    #         internal_divisory_dilated,
    #     )
    #     _, eroded_border = mt.detect_contours(
    #         eroded, return_img=True, only_external=True
    #     )
    #     if np.sum(eroded) > 0:
    #         _, eroded_border = mt.detect_contours(
    #             eroded, return_img=True, only_external=True
    #         )
    #         chamfered_border, cutted_corners = chamfer_smaller_corners(
    #             original_border, eroded_border, origin, region.img, path_radius
    #         )
    #         if np.sum(chamfered_border) < path_radius:
    #             return [], [], [], [], [], cutted_corners, total_sobreposition, eroded
    #         # agora divide o poligono em segmentos baseados nos angulos
    #         all_segments_eroded, labeled_segmented_eroded = (
    #             decompose_pol_cont_by_corners(chamfered_border)
    #         )
    #         # hora de encontrar a quadrilateralização do nosso contorno:
    #         line_ci1, line_ci2, closing_tip_1, closing_tip_2, internal_pol = (
    #             quadrilateralize_segmented_contour(
    #                 all_segments_eroded, origin, path_radius
    #             )
    #         )
    #         labeled_quadrilateralization = it.sum_imgs_colored(
    #             [line_ci1, line_ci2, closing_tip_1, closing_tip_2]
    #         )


def zig_zag_two_options_fermat(
    internal_border_img,
    lines,
    n_lines,
    new_path_radius,
    contours,
    base_frame,
    force_top,
):
    points_external = pt.extreme_points(internal_border_img, force_top=force_top)
    points_internal = pt.extreme_points(lines)
    # points_external_img = it.points_to_img(points_external, np.zeros(base_frame))
    new_zigzags = []
    extreme_points = separate_extreme_points(
        points_external, points_internal, internal_border_img, new_path_radius
    )
    for zig_zag_zag_zig in [0, 1]:
        bordacortada = border_cut(
            contours, lines, extreme_points, n_lines, base_frame, zig_zag_zag_zig
        )
        square_mask = getStructuringElement(
            MORPH_RECT, (int(new_path_radius * 2), int(new_path_radius * 2))
        )
        new_zigzag = mt.dilation(
            np.logical_or(bordacortada, lines), kernel_img=square_mask
        )
        _, contours2_img = mt.detect_contours(new_zigzag, return_img=True)
        contours2_img = clean_zigzag_over_extrusion(
            contours2_img, new_path_radius, base_frame
        )
        new_zigzags.append(contours2_img)
    return new_zigzags


def weave_route(
    source_route,
    region_img,
    path_radius_larg,
    path_radius_nosuperposition,
    sob_in,
    sob_out,
    sob_i_weav,
    isl_img,
):
    if np.size(source_route) == 0 or not np.any(source_route):
        return np.zeros_like(region_img, dtype=bool)
    separated_fail_imgs = find_internal_fails(
        region_img,
        source_route,
        path_radius_larg,
        path_radius_nosuperposition,
        sob_in,
        sob_out,
        isl_img,
    )
    with Timer("   Searching contacts"):
        connected_fails, interface_lines = connect_fails_to_zigzags(
            source_route,
            separated_fail_imgs,
            path_radius_larg,
            sob_in,
            sob_out,
            sob_i_weav,
            isl_img,
            path_radius_nosuperposition,
            only_inside=True,
        )
    successful_weavings = []
    with Timer("   Creating weavings"):
        all_connected_fails = np.zeros_like(region_img, dtype=bool)
        for fail, interface_line in zip(connected_fails, interface_lines):
            try:
                weaves = internal_weaving_cut(
                    interface_line,
                    path_radius_larg,
                    fail,
                    sob_i_weav,
                )
                all_connected_fails = np.logical_or(all_connected_fails, fail)
            except Exception:
                print("Weaving failed")
                continue
            successful_weavings.append((interface_line, weaves))
    new_route = copy.deepcopy(source_route)
    for interface_line, weaves in successful_weavings:
        new_route = it.image_subtract(new_route, interface_line)
        candidates = [it.sum_imgs([new_route, weave]).astype(bool) for weave in weaves]
        candidates = [sk._iterative_prune(c, 3) for c in candidates]
        if candidates:
            candidate_ends = [
                np.sum(mt.hitmiss_ends_v2(candidate)) for candidate in candidates
            ]
            new_route = candidates[int(np.argmin(candidate_ends))]
    return new_route, all_connected_fails


def zig_zag_two_options_simple(
    internal_border_img,
    lines,
    n_lines,
    contours,
    path_radius,
    base_frame,
    force_top,
):
    points_external = pt.extreme_points(
        internal_border_img.astype(np.uint8), force_top=force_top
    )
    points_internal = pt.extreme_points(lines)
    # points_external_img = it.points_to_img(points_external, np.zeros(base_frame))
    new_zigzags = []
    extreme_points = separate_extreme_points(
        points_external, points_internal, internal_border_img, path_radius
    )
    for zig_zag_zag_zig in [0, 1]:
        bordacortada = border_cut(
            contours, lines, extreme_points, n_lines, base_frame, zig_zag_zag_zig
        )
        contours2_img = np.logical_or(bordacortada, lines)
        new_zigzags.append(contours2_img)
    return new_zigzags


def zig_zag_third_option(superimposed_img, new_path_radius):
    new_zigzags = []
    # superposition = mt.dilation(
    #     self_img, kernel_size=round(new_path_radius * (dist_out / 100))
    # )
    eroded = mt.erosion(superimposed_img, kernel_size=new_path_radius)
    opened = mt.opening(eroded, kernel_size=5)
    _, bordacortada = mt.detect_contours(opened, return_img=True)
    new_zigzag = bordacortada
    _, bordacortada_img = mt.detect_contours(new_zigzag, return_img=True)
    new_zigzags.append(bordacortada_img)
    return new_zigzags


def separate_extreme_points(
    points_external, points_internal, internal_border_img, new_path_radius
):
    def too_close(pt1, pt2):
        dist = pt.distance_pts(pt1, pt2)
        if dist < new_path_radius * 4:
            return True
        return False

    def dislocated_pt(idx):
        candidates_area = np.zeros_like(internal_border_img, np.uint8)
        candidates_area[points_internal[idx][0], points_internal[idx][1]] = 1
        candidates_area = mt.dilation(
            candidates_area, kernel_size=(new_path_radius * 5)
        )
        candidates = pt.x_y_para_pontos(
            np.nonzero(np.logical_and(candidates_area, internal_border_img))
        )
        if idx == 0 or idx == 3:
            new_point = candidates[np.argmin(list(map(lambda x: x[0], candidates)))]
        else:
            new_point = candidates[np.argmax(list(map(lambda x: x[0], candidates)))]
        return new_point

    extreme_points = points_external.copy()
    if too_close(points_external[0], points_external[3]):
        extreme_points[0] = dislocated_pt(0)
        extreme_points[3] = dislocated_pt(3)
    if too_close(points_external[1], points_external[2]):
        extreme_points[1] = dislocated_pt(1)
        extreme_points[2] = dislocated_pt(2)
    return extreme_points


def internal_oscilatory_cut(
    new_contour, cruzamentos, extreme_internal_points, sentido, img
):
    borda_cortada = np.zeros_like(img)
    borda_normal = np.zeros_like(img)
    fila = new_contour.copy()
    fila = path_tools.set_first_pt_in_seq(fila, extreme_internal_points[0])
    if sentido:
        fila.reverse()
    counter = 0
    counter_pixels = 0
    last_change = 0
    counter_debug = 0
    for i in np.arange(0, len(fila)):
        borda_normal[fila[i][0]][fila[i][1]] = 1
        counter_pixels += 1
        y = fila[i][0]
        x = fila[i][1]
        ca = [y, x] == extreme_internal_points[0]
        cb = [y, x] == extreme_internal_points[1]
        cc = [y, x] == extreme_internal_points[2]
        cd = [y, x] == extreme_internal_points[3]
        ce = [y, x] in cruzamentos
        cn = False
        if i > 0:
            cn = last_change == fila[i - 1]
        if ce or cb:  # cq
            if cn:
                print(fila[i])
            if not cn:
                counter += 1
            last_change = fila[i]
        if counter % 2 == 0:
            borda_cortada[fila[i][0]][fila[i][1]] = 1
        counter_debug += 1
    return borda_cortada


def all_internal_routes(macro_areas, base_frame):
    rotas = np.zeros(base_frame)
    for ma in macro_areas:
        for la in ma.l_regions:
            r = la.route
        rotas = np.logical_or(rotas, r)
    return rotas


def all_external_trails(bridges, offsets, thin_walls, base_frame):
    rotas = np.zeros(base_frame)
    for r in bridges.cross_over_bridges:
        rotas = np.logical_or(rotas, r.img)
    for r in bridges.offset_bridges:
        rotas = np.logical_or(rotas, r.img)
    for r in offsets:
        rotas = np.logical_or(rotas, r.img)
    for r in thin_walls:
        rotas = np.logical_or(rotas, r.img)
    return rotas


def find_internal_fails(
    internal_area,
    route,
    path_radius_larg,
    pathe_radius_no_superposition,
    sob_in,
    sob_out,
    int_island_img,
    exclusion_areas=None,
):  # calcula e separa em imagens cada area nao coberta pelo ziguezague interno
    area = internal_area
    internal_trails = mt.dilation(route, kernel_size=pathe_radius_no_superposition)
    internal_fails = np.logical_and(area, np.logical_not(internal_trails))
    internal_fails = mt.opening(internal_fails, kernel_size=2)
    separated_imgs, _, _ = it.divide_by_connected(internal_fails)
    separated_imgs = list(
        filter(
            lambda x: it.longer_than(x, (path_radius_larg * 2)),
            separated_imgs,
        )
    )
    aaaaa = it.sum_imgs_colored(separated_imgs)
    aaaab = it.sum_imgs([area, internal_trails])

    superposition_area = diferential_superposition(
        internal_area,
        path_radius_larg,
        sob_in,
        sob_out,
        int_island_img,
        exclusion_areas=exclusion_areas,
    )
    superposition_area = mt.erosion(
        superposition_area, kernel_size=pathe_radius_no_superposition
    )
    sob_trails = mt.dilation(route, kernel_size=path_radius_larg)
    sob_fails = np.logical_and(superposition_area, np.logical_not(sob_trails))
    sob_fails = mt.opening(sob_fails, kernel_size=2)

    sum_fails = np.logical_or(sob_fails, internal_fails)

    separated_imgs, _, _ = it.divide_by_connected(sum_fails)
    separated_imgs = list(
        filter(
            lambda x: it.longer_than(x, (path_radius_larg * 2)),
            separated_imgs,
        )
    )
    aaaaaa = it.sum_imgs_colored(separated_imgs)
    # if aaaaaa != []:
    # aaaaab = it.sum_imgs([superposition_area, sob_trails, aaaaaa.astype(bool) * 5])
    return separated_imgs


def zigzag_region_next2fail(separated_fail_imgs, macro_areas, mask_line):
    # determina a qual zzarea deve ser conectada a falha, o criterio eh a maior area de conexao
    fail_reg = {}
    for i, fail in enumerate(separated_fail_imgs):
        reg_list = []
        sums = []
        for j, reg in enumerate(macro_areas):
            for la in reg.l_regions:
                r = la.route
                vertical_trail = mt.dilation(r, kernel_img=mask_line)
                area_conjunta = np.logical_and(fail, vertical_trail)
                if np.sum(area_conjunta) > 0:
                    reg_list.append(j)
                    sums.append(np.sum(area_conjunta))
        if sums:
            fail_reg.update({i: reg_list[np.argmax(sums)]})
    return fail_reg


def connect_fails_to_zigzags(
    old_zigzag,
    separated_fail_imgs,
    path_radius,
    sob_in,
    sob_out,
    sob_weav,
    island_img,
    path_radius_no_superposition,
    only_inside=False,
    connected_fails_inner=None,
    older_zigzag=None,
):
    contacts_pts = []
    all_connected_fails = np.zeros_like(old_zigzag)
    connected_fails = []
    for j, fail_img in enumerate(separated_fail_imgs):  # aqui comeca uma operacao nova
        if only_inside:
            fail_img = it.cut_outside_the_box(fail_img, old_zigzag)
        fail_img = mt.closing(fail_img, kernel_size=path_radius_no_superposition)
        contact_down, extensions_down, new_fail_img_down = extend_until_it_touches(
            fail_img,
            "up",
            path_radius_no_superposition,
            old_zigzag,
            older_zigzag,
            connected_fails_inner,
        )
        contact_up, extensions_up, new_fail_img_up = extend_until_it_touches(
            fail_img,
            "down",
            path_radius_no_superposition,
            old_zigzag,
            older_zigzag,
            connected_fails_inner,
        )
        # lengths = [
        #     len(pt.img_to_points(contact_down)),
        #     len(pt.img_to_points(contact_up)),
        # ]
        # zigzag_contact = [contact_down, contact_up][(np.argmax(lengths))]
        contact_down_points = pt.img_to_points(contact_down)
        contact_up_points = pt.img_to_points(contact_up)
        lengths = [
            contact_hight(contact_down_points, path_radius_no_superposition),
            contact_hight(contact_up_points, path_radius_no_superposition),
        ]
        zigzag_contact = [
            contact_down,
            contact_up,
        ][np.argmax(lengths)]
        new_fail = [new_fail_img_down, new_fail_img_up][np.argmax(lengths)]
        if np.sum(zigzag_contact) > 0:
            _, contact_xs = np.nonzero(zigzag_contact)
            contact_xs = [np.min(contact_xs), np.max(contact_xs)]
            pts_zigzag_contact = pt.img_to_points(zigzag_contact)
            pts_zigzag_contact = sorted(pts_zigzag_contact, key=lambda x: x[1])
            pts_zigzag_contact_extremes = [
                pts_zigzag_contact[0],
                pts_zigzag_contact[-1],
            ]
            contacts_pts.append(pts_zigzag_contact_extremes)
            # new_fail = copy.deepcopy(fail_img)
            new_fail[:, : contact_xs[0]] = 0  # zera tudo antes
            new_fail[:, (contact_xs[1] + 1) :] = 0  # zera tudo depois
            line_kernel = disk(path_radius_no_superposition)
            line_image = np.zeros_like(line_kernel)
            center_row = path_radius_no_superposition  # line do centro
            line_image[center_row, :] = 1  # Preenche a line do centro
            new_fail = mt.opening(new_fail, kernel_img=line_image)
            if np.sum(new_fail) > 0:
                pts_fail_contact = pt.img_to_points(new_fail)
                pts_fail_contact = sorted(pts_fail_contact, key=lambda x: x[1])
                pts_fail_contact_extremes = [pts_fail_contact[0], pts_fail_contact[-1]]
                canvas = np.zeros_like(old_zigzag)
                canvas = it.draw_line(zigzag_contact, *pts_fail_contact_extremes)
                canvas = it.draw_line(
                    canvas, pts_zigzag_contact_extremes[0], pts_fail_contact_extremes[0]
                )
                canvas = it.draw_line(
                    canvas, pts_zigzag_contact_extremes[1], pts_fail_contact_extremes[1]
                )
                _, connected_fail = mt.detect_contours(
                    np.logical_or(new_fail, canvas), return_img=True, only_external=True
                )
                connected_fail = it.fill_internal_area(
                    connected_fail, np.ones_like(canvas), True
                )
                connected_fails.append(it.sum_imgs([connected_fail, zigzag_contact]))
                all_connected_fails = np.logical_or(all_connected_fails, connected_fail)
        else:
            pass
    # ATE AQUI OK arrumar o novo fail pra frente
    eroded_connected_fails = []
    all_eroded_connected_fails = np.zeros_like(old_zigzag)
    if connected_fails_inner is not None:
        divided_connected_fails_inner = it.divide_by_connected(connected_fails_inner)[0]
    for cf in connected_fails:
        area_center = pt.points_center(pt.img_to_points(cf > 0))
        line_ys = [point[0] for point in pt.img_to_points(cf > 1)]
        extension = 0
        if path_radius_no_superposition % 2 == 0:
            extension = extension + 1
        mask_line = np.zeros(
            [
                path_radius_no_superposition + extension,
                path_radius_no_superposition + extension,
            ]
        )
        mask_line[:, int((path_radius_no_superposition + extension) / 2)] = 1
        mask_circ = disk(path_radius_no_superposition)
        selective_kernel = mask_circ.copy()
        the_other = mask_line.copy()
        if area_center[0] > (max(line_ys) + min(line_ys)) / 2:
            selective_kernel[: int((path_radius_no_superposition))] = 0
            the_other[int((path_radius_no_superposition / 2)) + 1 :] = 0
        else:
            selective_kernel[int((path_radius_no_superposition)) + 1 :] = 0
            the_other[: int((path_radius_no_superposition / 2))] = 0
        eroded_fail_bef = mt.erosion(
            (cf > 0).astype(np.uint8), kernel_img=selective_kernel
        )
        extremes_dilated = mt.dilation(
            mt.hitmiss_ends_v2(cf > 1), kernel_size=path_radius_no_superposition
        )
        reduced_contact = it.image_subtract(cf > 1, extremes_dilated)
        eroded_fail = it.sum_imgs(
            [eroded_fail_bef, mt.dilation(reduced_contact, the_other)]
        )
        eroded_closed_fail = mt.closing(
            eroded_fail, kernel_size=int(path_radius_no_superposition)
        )
        if np.sum(eroded_closed_fail) > 0:
            eroded_closed_fail = it.take_the_bigger_area(
                eroded_closed_fail.astype(bool)
            )
            if connected_fails_inner is not None:
                eroded_closed_fail = it.connected_element(
                    eroded_closed_fail,
                    divided_connected_fails_inner,
                )
            eroded_connected_fails.append(eroded_closed_fail)
            all_eroded_connected_fails = np.logical_or(
                all_eroded_connected_fails, eroded_closed_fail
            )
    separated, _, _ = it.divide_by_connected(all_eroded_connected_fails)

    new_conections = []
    cleanned_separated = []
    for fail in separated:
        if older_zigzag is not None:
            interface_line = np.logical_and(fail, older_zigzag)
        else:
            interface_line = np.logical_and(fail, old_zigzag)
        line_points = pt.img_to_points(mt.hitmiss_ends_v2(interface_line))
        if len(line_points) != 2:
            new_line = it.take_the_bigger_area(interface_line)
            other_lines = it.image_subtract(interface_line, new_line)
            a = it.image_subtract(
                fail, mt.dilation(other_lines, kernel_size=path_radius_no_superposition)
            )
            b = mt.opening(a, kernel_size=path_radius_no_superposition)
            if np.sum(b) == 0:
                new_line = interface_line
                new_separated = fail
            else:
                c = it.take_the_bigger_area(b)
                d = np.logical_or(c, new_line)
                e = mt.closing(d, kernel_size=int(path_radius_no_superposition * 4))
                new_line = np.logical_and(e, old_zigzag)
                new_separated = np.logical_or(e, new_line)
            # line_points = pt.img_to_points(mt.hitmiss_ends_v2(new_line))
        else:
            new_line = interface_line
            new_separated = fail
        # new_separated = it.image_subtract(new_separated,new_line)
        new_conections.append(new_line)
        cleanned_separated.append(new_separated)
    all_new_conections = it.sum_imgs(new_conections)
    all_cleanned_separated = it.sum_imgs(cleanned_separated)
    aaaa = it.sum_imgs([all_new_conections, all_cleanned_separated * 2, old_zigzag])
    return cleanned_separated, new_conections


def extend_until_it_touches(
    fail_img,
    sentido,
    path_radius_no_superposition,
    old_zigzag,
    older_zigzag=None,
    connected_fails_inner=None,
):
    num_parts = 99
    extension = 0
    counter_tries = 0
    if path_radius_no_superposition % 2 == 0:
        extension = extension + 1
    interface_line = np.zeros_like(fail_img)
    while (
        (num_parts > 1 or np.sum(interface_line) == 0)
        and extension < path_radius_no_superposition * 2.5
        or counter_tries < 5
    ):
        mask_line = np.zeros(
            [
                path_radius_no_superposition + extension,
                path_radius_no_superposition + extension,
            ]
        )
        mask_line[:, int((path_radius_no_superposition + extension) / 2)] = 1
        selective_kernel = mask_line.copy()
        if sentido == "down":
            selective_kernel[
                int((path_radius_no_superposition + extension) / 2) + 1 :
            ] = 0
        elif sentido == "up":
            selective_kernel[: int((path_radius_no_superposition + extension) / 2)] = 0
        dilated_fail_img = mt.dilation(
            fail_img.astype(np.uint8), kernel_img=selective_kernel
        )
        fail_over_zigzag = np.add(
            dilated_fail_img,
            old_zigzag,
        )
        interface_line = fail_over_zigzag == 2
        _, labeled, num_parts = it.divide_by_connected(interface_line)
        extension = extension + 2
        counter_tries += 1
    extension = extension + 2
    mask_line = np.zeros(
        [
            path_radius_no_superposition + extension,
            path_radius_no_superposition + extension,
        ]
    )
    mask_line[:, int((path_radius_no_superposition + extension) / 2)] = 1
    selective_kernel = mask_line.copy()
    if sentido == "down":
        selective_kernel[int((path_radius_no_superposition + extension) / 2) + 1 :] = 0
    elif sentido == "up":
        selective_kernel[: int((path_radius_no_superposition + extension) / 2)] = 0
    dilated_fail_img = mt.dilation(
        fail_img.astype(np.uint8), kernel_img=selective_kernel
    )
    fail_over_zigzag = np.add(
        dilated_fail_img,
        old_zigzag,
    )
    interface_line = fail_over_zigzag == 2
    _, labeled, num_parts = it.divide_by_connected(interface_line)
    # extension = extension + 2
    if connected_fails_inner is not None:
        divided_internal_fails = it.divide_by_connected(connected_fails_inner)[0]
    else:
        divided_internal_fails = []
    if num_parts > 1:
        weave_check = it.sum_imgs(
            [
                connected_fails_inner,
                dilated_fail_img,
            ]
        )
        correspondence = (weave_check == 2).any()
        if not correspondence:
            # and (extension >= path_radius_no_superposition * 2):
            interface_line = it.take_the_bigger_area(labeled.astype(bool))
        else:
            new_fail = mt.closing(
                it.connected_element(dilated_fail_img, divided_internal_fails),
                kernel_size=path_radius_no_superposition,
            )
            new_fail_over_zigzag = it.sum_imgs([new_fail, old_zigzag])
            new_fail_over_older_zigzag = it.sum_imgs([new_fail, older_zigzag])
            interface_line = new_fail_over_older_zigzag == 2
            interface_line = it.take_the_bigger_area(interface_line)
            return interface_line, extension, new_fail
    return interface_line, extension, dilated_fail_img


def contact_hight(points, path_radius_no_superposition):
    if not points:
        return 0
    y_coordinates = [point[0] for point in points]
    y_difference = max(y_coordinates) - min(y_coordinates)
    if y_difference > path_radius_no_superposition * 2:
        return 0
    return len(points)


def equidistant_in_seq(line, path_radius, sob_inwards, origin_pt=[]):
    line_img = copy.deepcopy(line)
    endpoints_img = mt.hitmiss_ends_v2(line_img.astype(bool))
    endpoints = pt.img_to_points(endpoints_img)
    if len(endpoints) > 2:
        a, aa = sk.segment_skeleton(line_img)
        lens = [len(x) for x in aa]
        idx1 = lens.index(max(lens))
        lst_copy = lens.copy()
        lst_copy[idx1] = float("-inf")  # Remove the biggest
        idx2 = lst_copy.index(max(lst_copy))
        idxs = set([idx1, idx2])
        toremove = tuple(x for i, x in enumerate(aa) if i not in idxs)
        line_toremove = np.zeros_like(line_img)
        for lin in toremove:
            b = pt.invert_x_y([list(x[0]) for x in lin])
            c = it.points_to_img(b, np.zeros_like(line_img))
            line_toremove = it.sum_imgs([line_toremove, c])
        line_img_cut = it.image_subtract(line_img, line_toremove)
        line_img, _, _ = sk.prune(line_img_cut, iterative_prune=2)
        endpoints_img = mt.hitmiss_ends_v2(line_img.astype(bool))
        endpoints = pt.img_to_points(endpoints_img)
        print("tentando cortar os galhos menores")
    if len(origin_pt) > 0:
        first, _ = pt.closest_point(origin_pt, endpoints)
        last = list(filter(lambda x: x != first, endpoints))[0]
    else:
        np.sort(endpoints, 1)[0]
        [first, last] = endpoints
    pontos_org = path_tools.line_img_to_freeman_chain(line_img, first)
    line_img = it.points_to_img(pontos_org, np.zeros_like(line_img))
    # while n_origens % 2 != 1:
    origens_pontos = [pontos_org[0]]
    division_distance = round(2 * (path_radius * (100 - sob_inwards)) / 100)
    copied_origin = copy.deepcopy(line_img)
    while np.sum(copied_origin.astype(np.uint8)) > 0:
        canvas = np.zeros_like(line_img, np.uint8)
        centro = origens_pontos[-1]
        area_distance = it.draw_circle(canvas, centro, division_distance)
        candidates = np.logical_and(area_distance, copied_origin)
        candidates = pt.img_to_points(candidates)
        if candidates:
            new_point_candidates = pt.most_distant_from(
                origens_pontos[-1], candidates, give_second=True
            )
            indexes = [pontos_org.index(x) for x in new_point_candidates]
            new_point = pontos_org[np.min(indexes)]
            dist = pt.distance_pts(new_point, origens_pontos[-1])
            if dist > (3 * division_distance) / 4:
                origens_pontos.append(new_point)
        else:
            pass
        copied_origin = np.logical_and(copied_origin, np.logical_not(area_distance))
    origens_pontos[-1] = last
    origens_pontos = path_tools.rotate_if_last_is_closest(origens_pontos)
    aaa = it.sum_imgs_colored(
        [it.points_to_img([x], np.zeros_like(line_img)) for x in origens_pontos]
    )
    return origens_pontos


def equidistant_by_proximity(line_img, origin_lst, path_radius, sob_inwards):
    # n_origens = 0
    endpoints_img = mt.hitmiss_ends_v2(line_img.astype(bool))
    endpoints = pt.img_to_points(endpoints_img)
    first, _ = pt.closest_point(origin_lst[0], endpoints)
    last = list(filter(lambda x: x != first, endpoints))[0]
    if len(endpoints) > 2:
        newlineimg, _, _ = sk.prune(line_img, [], iterative_prune=1)
        endpoints_img = mt.hitmiss_ends_v2(newlineimg.astype(bool))
        endpoints = pt.img_to_points(endpoints_img)
        first, _ = pt.closest_point(origin_lst[0], endpoints)
        last = list(filter(lambda x: x != first, endpoints))[0]
    elif len(endpoints) < 2:
        first, _ = pt.closest_point(origin_lst[0], endpoints)
        last = first
    origens_pontos = []
    for origin_pt in origin_lst:
        copied_origin = copy.deepcopy(line_img)
        canvas = np.zeros_like(line_img, np.uint8)
        centro = origin_pt
        division_distance = int(round((path_radius * 2 * (1 - sob_inwards / 100))))
        area_distance = it.draw_circle(canvas, centro, division_distance)
        candidate, _ = pt.closest_point(centro, pt.img_to_points(copied_origin))
        origens_pontos.append(candidate)
        copied_origin = np.logical_and(copied_origin, np.logical_not(area_distance))
        # n_origens = len(origens_pontos)
    origens_pontos[0] = first
    origens_pontos[-1] = last
    origens_pontos = path_tools.rotate_if_last_is_closest(origens_pontos)
    aaa = it.points_to_img(origens_pontos, np.zeros_like(line_img))
    return origens_pontos


def internal_cut(
    new_contour,
    new_contour_img,
    tranv_points_ci1,
    tranv_points_ci2,
    extreme_internal_points,
    repeated=[],
    init_counter=0,
):
    repeated_points = repeated.copy()
    transversal_options_ci1 = np.zeros(len(tranv_points_ci1), int)
    transversal_options_ci2 = np.zeros(len(tranv_points_ci2), int)
    eip = copy.deepcopy(extreme_internal_points)
    fila = new_contour.copy()
    fila = path_tools.set_first_pt_in_seq(fila, eip[0])
    ordem_na_fila_pontos = []
    for p in fila:
        if p in eip:
            ordem_na_fila_pontos.append(p)
    ordem_na_fila_pontos_idx = [ordem_na_fila_pontos.index(x) for x in eip]
    if ordem_na_fila_pontos_idx[1] == 3:
        fila.reverse()
        fila = path_tools.set_first_pt_in_seq(fila, eip[0])
    borda_cortada = np.zeros_like(new_contour_img)
    borda_normal = np.zeros_like(new_contour_img)
    # lines_transversais = new_contour_img.copy()
    counter = init_counter
    counter_pixels = 0
    last_change = 0
    # B = it.points_to_img(new_contour, np.zeros_like(new_contour_img))
    # D = np.logical_and(lines_transversais, B)
    # repeated_points_img = it.points_to_img(repeated_points, np.zeros_like(new_contour_img))
    # D = it.image_subtract(D, repeated_points_img)
    # cruzamentos = pt.x_y_para_pontos(np.nonzero(D))
    crossings = [opt[0] for opt in tranv_points_ci1 + tranv_points_ci2]
    crossings = list(filter(lambda x: x not in eip, crossings))
    for i in np.arange(0, len(fila)):
        borda_normal[fila[i][0]][fila[i][1]] = 1
        counter_pixels += 1
        y = fila[i][0]
        x = fila[i][1]
        ca = [y, x] == eip[0]
        cb = [y, x] == eip[1]
        cc = [y, x] == eip[2]
        cd = [y, x] == eip[3]
        ce = [y, x] in crossings
        cf = [y, x] in repeated_points
        cg = [y, x] in [x[0] for x in tranv_points_ci1]
        ci = False
        cj = False
        if cg:
            intex_thispoint_in_ci1 = [x[0] for x in tranv_points_ci1].index([y, x])
            if intex_thispoint_in_ci1 + 1 <= len([x[0] for x in tranv_points_ci1]) - 1:
                ci = tranv_points_ci1[intex_thispoint_in_ci1 + 1][0] in repeated_points
        ch = [y, x] in [x[0] for x in tranv_points_ci2]
        if ch:
            intex_thispoint_in_ci2 = [x[0] for x in tranv_points_ci2].index([y, x])
            if intex_thispoint_in_ci2 + 1 <= len([x[0] for x in tranv_points_ci2]) - 1:
                cj = tranv_points_ci2[intex_thispoint_in_ci2 + 1][0] in repeated_points
        cn = False
        if i > 0:
            cn = (
                last_change == fila[i - 1]
            )  # does not let the counter increment if the last change was the same point as the previous one
        if ce or cc or ca:  # cq
            if cf and counter % 2 == 1:
                # print("passei")
                continue
            elif not cn and (ci or cj) and cg and counter % 2 == 1:
                indexpoint = [x[0] for x in tranv_points_ci1].index([y, x])
                transversal_options_ci1[indexpoint + 1] = 1
                repeated_points.remove(tranv_points_ci1[intex_thispoint_in_ci1 + 1][0])
                counter += 1
                ck = True
            elif not cn and (ci or cj) and ch and counter % 2 == 1:
                indexpoint = [x[0] for x in tranv_points_ci2].index([y, x])
                transversal_options_ci2[indexpoint + 1] = 1
                repeated_points.remove(tranv_points_ci2[intex_thispoint_in_ci2 + 1][0])
                counter += 1
                ck = True
            if not cn:
                counter += 1
            last_change = fila[i]
        if counter % 2 == 0:
            borda_cortada[fila[i][0]][fila[i][1]] = 1
    # aaaaaa = it.sum_imgs_colored([lines_transversais, borda_cortada])
    return borda_cortada, transversal_options_ci1, transversal_options_ci2


def weaving_zigzag(
    new_contour,
    new_contour_img,
    # lines_transversais,
    # lines_limitrofes,
    pts_trns_origin,
    pts_ci1_superimposed,
    pts_ci2_superimposed,
    extr_int_pts,
    repeated_points=[],
):
    inverted_pts_ci1_superimposed = pts_ci1_superimposed[::-1]
    inverted_pts_ci2_superimposed = pts_ci2_superimposed[::-1]
    inverted_origin_pts = pts_trns_origin[::-1]
    cutted_border, trns_opt_c1, trns_opt_c2 = internal_cut(
        new_contour,
        new_contour_img,
        inverted_pts_ci1_superimposed,
        pts_ci2_superimposed,
        extr_int_pts,
        repeated_points,
    )

    lines_transversais, lines_limitrofes = bottleneck.draw_transversal_lines(
        new_contour_img,
        inverted_origin_pts,
        inverted_pts_ci1_superimposed,
        pts_ci2_superimposed,
        trns_opt_c1,
        trns_opt_c2,
    )

    new_zigzag = np.logical_or(lines_transversais, cutted_border)

    _, _, n = it.divide_by_connected(new_zigzag)
    # reference_points_b = pt.x_y_para_pontos(np.nonzero(mt.hitmiss_ends_v2(new_zigzag)))
    if n > 1:
        extr_int_pts = [
            extr_int_pts[0],
            extr_int_pts[2],
            extr_int_pts[1],
            extr_int_pts[3],
        ]
        print("   Corrected sequence: b and c inverted")
        cutted_border, trns_opt_c1, trns_opt_c2 = internal_cut(
            new_contour,
            new_contour_img,
            pts_ci1_superimposed,
            inverted_pts_ci2_superimposed,
            extr_int_pts,
            repeated_points,
        )

        lines_transversais, lines_limitrofes = bottleneck.draw_transversal_lines(
            new_contour_img,
            pts_trns_origin,
            pts_ci1_superimposed,
            inverted_pts_ci2_superimposed,
            trns_opt_c1,
            trns_opt_c2,
        )

        new_zigzag = np.logical_or(lines_transversais, cutted_border)

    cutted_border_b, trns_opt_c1_b, trns_opt_c2_b = internal_cut(
        new_contour,
        new_contour_img,
        pts_ci1_superimposed,
        inverted_pts_ci2_superimposed,
        extr_int_pts,
        repeated_points,
        init_counter=1,
    )
    lines_transversais_b, lines_limitrofes_b = bottleneck.draw_transversal_lines(
        new_contour_img,
        pts_trns_origin,
        pts_ci1_superimposed,
        inverted_pts_ci2_superimposed,
        trns_opt_c1_b,
        trns_opt_c2_b,
    )
    new_zigzag_b = np.logical_or(lines_transversais_b, cutted_border_b)
    _, _, n = it.divide_by_connected(new_zigzag_b)
    # reference_points_b = pt.x_y_para_pontos(np.nonzero(mt.hitmiss_ends_v2(new_zigzag)))
    if n > 1:
        extr_int_pts = [
            extr_int_pts[0],
            extr_int_pts[2],
            extr_int_pts[1],
            extr_int_pts[3],
        ]
        print("   Corrected sequence: b and c inverted")
        cutted_border_b, trns_opt_c1_b, trns_opt_c2_b = internal_cut(
            new_contour,
            new_contour_img,
            pts_ci1_superimposed,
            inverted_pts_ci2_superimposed,
            extr_int_pts,
            repeated_points,
            init_counter=1,
        )

        lines_transversais_b, lines_limitrofes_b = bottleneck.draw_transversal_lines(
            new_contour_img,
            pts_trns_origin,
            pts_ci1_superimposed,
            inverted_pts_ci2_superimposed,
            trns_opt_c1_b,
            trns_opt_c2_b,
        )

        new_zigzag_b = np.logical_or(lines_transversais_b, cutted_border_b)

    lines_limitrofes_separadas, _, _ = it.divide_by_connected(lines_limitrofes)
    for line in lines_limitrofes_separadas:
        superposition = np.sum(np.logical_and(line, new_zigzag))
        if superposition < 4:
            new_zigzag = np.logical_or(new_zigzag, line)
    for line in lines_limitrofes_separadas:
        superposition = np.sum(np.logical_and(line, new_zigzag_b))
        if superposition < 4:
            new_zigzag_b = np.logical_or(new_zigzag_b, line)
    aaaa = it.sum_imgs(
        [new_zigzag, it.points_to_img(repeated_points, np.zeros_like(new_zigzag))]
    )
    aaaaa = it.sum_imgs(
        [new_zigzag_b, it.points_to_img(repeated_points, np.zeros_like(new_zigzag))]
    )
    return new_zigzag, new_zigzag_b
