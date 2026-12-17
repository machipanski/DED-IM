from easygui import multenterbox, fileopenbox, buttonbox, choicebox, msgbox, enterbox
from components.files import System_Paths
import os
import re
from typing import List


def ask_load_or_begin():
    """Uses easygui to ask about a new document or load a saved file"""
    msg = "Welcome! Where do we begin?"
    choices = ["Load", "New project", "Cancel"]
    reply = buttonbox(msg, choices=choices)
    return reply

def load_model(folders: System_Paths) -> List[str]:
    """Opens a box to explore files and captures the path"""
    os.chdir(folders.input)
    path_input = fileopenbox(msg="Select an Model input file", filetypes=["*.pgm;*.stl;*.STL", "*.STL", "*.pgm", "*.stl", "*.*"], default="*.pgm;*.stl;*.STL")
    file_name = re.sub(folders.input, "", path_input)
    os.chdir(folders.home)
    return path_input, file_name

def load_HDF5(folders: System_Paths) -> List[str]:
    """Opens a box to explore files and captures the path"""
    os.chdir(folders.output)
    path_input = fileopenbox(msg="Select an HDF5 file", filetypes=["*.hdf5"], default="*.hdf5")
    file_name = re.sub(folders.input, "", path_input)
    os.chdir(folders.home)
    folders.save_file_name = file_name
    return path_input, file_name

def load_Gcode(folders: System_Paths) -> List[str]:
    """Opens a box to explore files and captures the path"""
    os.chdir(folders.output)
    path_input = fileopenbox(msg="Select a file", filetypes=["*.gcode", "*.nc", "*.tap"], default="*.gcode")
    file_name = re.sub(folders.input, "", path_input)
    os.chdir(folders.home)
    return path_input, file_name

def load_DXF(folders: System_Paths) -> List[str]:
    """Opens a box to explore files and captures the path"""
    os.chdir(folders.output)
    path_input = fileopenbox(msg="Select a file", filetypes=["*.dxf, .DXF"], default="*.dxf, .DXF")
    file_name = re.sub(folders.input, "", path_input)
    os.chdir(folders.home)
    return path_input, file_name

def load_and_rename_hdf5(folders: System_Paths) -> str | None:
    """Selects an HDF5 file, asks for a new name, and renames its metadata and file."""
    file_path, file_name = load_HDF5(folders)
    if not file_path:
        return None

    current_name = os.path.splitext(os.path.basename(file_path))[0]
    new_name = enterbox(
        "Enter the new HDF5 file name:",
        "Rename HDF5 file",
        default=current_name,
    )
    if not new_name:
        return None

    try:
        return folders.rename_hdf5_file(file_path, new_name)
    except (OSError, ValueError) as error:
        msgbox(str(error), "Could not rename HDF5 file")
        return None


def ask_parameters_constructor(msg, title, fieldNames, fieldDefs):
    """Basic model to create the box to ask for parameters"""
    fieldValues = multenterbox(msg, title, fieldNames, fieldDefs)
    while 1:
        if fieldValues is None:
            break
        errmsg = ""
        for i in range(len(fieldNames)):
            if fieldValues[i].strip() == "":
                errmsg = errmsg + ('"%s" is a required field.\n\n' % fieldNames[i])
        if errmsg == "":
            break
        fieldValues = multenterbox(errmsg, title, fieldNames, fieldValues)
        print("   Reply was:", fieldValues)
    fieldValues = [float(x) for x in fieldValues]
    return fieldValues


def ask_parameters_input():
    """Asks for all slicing parameters, allowing changes to what is already standardized"""
    msg = "Slicing parameters"
    title = "Slicing parameters"
    fieldNames = [
        "DPI",
        "First Layer Height(mm)",
        "Second and Third Layer Height(mm)",
        "Fourth and beyond Layer Height(mm)",
    ]
    fieldDefs = [300, 3, 1.5, 2]
    return ask_parameters_constructor(msg, title, fieldNames, fieldDefs)


def ask_parameters_thin_walls(configurations):
    """Asks for thin walls parameters, allowing changes to what is already standardized"""
    d_tw, fst_d_tw, sob_tw_per, name_prog = select_or_input(
        configurations, thinwalls=True
    )
    return d_tw, fst_d_tw, sob_tw_per, name_prog


def ask_parameters_offsets(configurations):
    """Asks for offsets mapping parameters, allowing changes to what is already standardized"""
    [d_cont, frst_d_cont, sob_cont_per, name_prog] = select_or_input(
        configurations, contours=True
    )
    msg = "Contour parameters"
    title = "Contour parameters"
    fieldNames = [
        "Maximum void(%)",
        "Maximum external contours(nº)",
        "Maximum internal contours(nº)",
    ]
    fieldDefs = [1, 2, 2]
    [void_max, external_max, internal_max] = ask_parameters_constructor(
        msg, title, fieldNames, fieldDefs
    )
    return (
        void_max,
        external_max,
        internal_max,
        d_cont,
        frst_d_cont,
        sob_cont_per,
        name_prog,
    )


def ask_parameters_bridges(configurations):
    """Asks for bridge mapping parameters, allowing changes to what is already standardized"""
    d_bridg, frst_d_bridg, sob_bridg_per, name_prog = select_or_input(
        configurations, bottlenecks=True
    )
    msg = "Bridges parameters"
    title = "Bridges parameters"
    fieldNames = ["Minimum internal passages", "Connect Offset with Bridges"]
    fieldDefs = [2, 1]
    n_max, connect_offsets = ask_parameters_constructor(
        msg, title, fieldNames, fieldDefs
    )
    return n_max, d_bridg, frst_d_bridg, sob_bridg_per, name_prog, connect_offsets


def ask_parameters_bulky(configurations):
    """Asks for zigzag mapping parameters, allowing changes to what is already standardized"""
    d_larg_zz, frst_d_larg_zz, sob_tw_larg, name_prog_zz = select_or_input(
        configurations, wide=True
    )
    d_larg_w, frst_d_larg_w, sob_tw_larg, name_prog_w = select_or_input(
        configurations, weav=True
    )
    msg = "Wide parameters"
    title = "Wide parameters"
    fieldNames = [
        "Style (1= monotonic, 2=weaving, 3=channels)",
        "Max number of tracks to consider for weaving",
    ]
    fieldDefs = [3, 4]
    style, large_weaving_limmit = ask_parameters_constructor(
        msg, title, fieldNames, fieldDefs
    )
    return d_larg_zz, frst_d_larg_zz, d_larg_w, frst_d_larg_w, sob_tw_larg, name_prog_zz, name_prog_w, large_weaving_limmit, style


def ask_parameters_bulky_routes(configurations):
    """Asks for zigzag mapping parameters, allowing changes to what is already standardized"""
    msg = "Wide parameters"
    title = "Wide parameters"
    fieldNames = [
        "Style (0=Fermat zigzag, 1=Simple zigzag)",
        "sobreposição(%) interna",
        "sobreposição(%) externa",
        "sobreposição(%) passo do zigzag",
        "sobreposição(%) passo do weaving",
    ]
    fieldDefs = [1, 50, 50, 50, 50]
    style, sob_int, sob_out, sob_zig, sob_weaving = ask_parameters_constructor(
        msg, title, fieldNames, fieldDefs
    )
    return style, sob_int, sob_out, sob_zig, sob_weaving


def ask_parameters_offset_routes(configurations):
    """Asks for offset route parameters, allowing changes to what is already standardized"""
    msg = "Contour routes parameters"
    title = "Contour routes parameters"
    fieldNames = [
        "Spiralize outer Contour",
        "Spiralize inner Contour",
        "Ammendment percentage",
    ]
    fieldDefs = [1, 1, 0.7]
    [outer_spiral, inner_spiral, amendment_size] = ask_parameters_constructor(
        msg, title, fieldNames, fieldDefs
    )
    return outer_spiral, inner_spiral, amendment_size


def ask_parameters_internal_routes():
    """Asks for internal routes parameters"""
    msg = "Internal routes parameters"
    title = "Internal routes parameters"
    fieldNames = [
        "External regions overlap(%)",
        "Internal regions overlap(%)",
        "Weaving overlap(%)",
    ]
    fieldDefs = [50, 50, 50]
    return ask_parameters_constructor(msg, title, fieldNames, fieldDefs)


def ask_parameters_weaving():
    """Asks if internal weaving will be applied"""
    msg = "Internal Weaving parameters"
    title = "Internal Weaving parameters"
    fieldNames = ["Internal Weaving? (1yes/0no)", "new weavings sobrep"]
    fieldDefs = [1, 43]
    return ask_parameters_constructor(msg, title, fieldNames, fieldDefs)


def ask_parameters_rotation():
    """Asks for the rotation angle of the Gcode"""
    msg = "Gcode rotation parameters"
    title = "Gcode rotation parameters"
    fieldNames = ["Rotation angle (degrees)"]
    fieldDefs = [0]
    return ask_parameters_constructor(msg, title, fieldNames, fieldDefs)


def ask_parameters_Gcode():
    """Asks for the parameters for production, allowing changes to what is already standardized"""
    msg = "Gcode parameters"
    title = "Gcode parameters"
    fieldNames = [
        "Movement speed_empty(mm/m)",
        "Pause between internal and external(ms)",
        "Pause between layers(ms)",
        "Substrate coordinates y(mm)",
        "Substrate coordinates x(mm)",
        "Cut coordinates y(mm)",
        "Cut coordinates x(mm)",
    ]
    fieldDefs = [500, 60000, 400000, 0, 0, 0, 00]
    return ask_parameters_constructor(msg, title, fieldNames, fieldDefs)


def select_or_input(
    configuracoes, thinwalls=False, contours=False, bottlenecks=False, wide=False, weav=False,
):
    if thinwalls:
        called_region = "Thin Walls"
    elif contours:
        called_region = "contours"
    elif bottlenecks:
        called_region = "bottleneck"
    elif wide:
        called_region = "wide_areas"
    elif weav:
        called_region = "weaving_channels"
    item_list = [
        x["name"]
        for x in configuracoes.lista_programas
        if x["used_region"] == called_region
    ]
    selected_item = choicebox(
        f"Select the soldering program for {called_region}:",
        "Select Item",
        item_list + ["Add New Item"],
    )
    if selected_item == "Add New Item":
        field_names = [
            "name",
            "filling_strategy",
            "bead_diameter",
            "bead_diameter_in_first_layer",
            "bead_superposition",
            "travel_speed",
            "wire_speed",
            "voltage",
            "on_pause",
            "off_pause",
        ]
        field_values = multenterbox(
            "Enter values for the fields:", "Input New Values", field_names
        )
        if field_values is not None:
            msgbox(f"New configuration", "Entered Values")
            configuracoes.save_program(
                name=field_values[0],
                used_region=called_region,
                filling_strategy=field_values[1],
                diambead_diameter_cord=field_values[2],
                diam_bead_first_layer=field_values[3],
                bead_superposition=field_values[4],
                travel_speed=field_values[5],
                wire_speed=field_values[6],
                voltage=field_values[7],
                on_pause=field_values[8],
                off_pause=field_values[9],
            )
            d_ext = field_values[2]
            sob_ext_per = field_values[3]
            name_prog = field_values[0]
            return float(d_ext), float(sob_ext_per), name_prog
        else:
            msgbox("Input was cancelled.", "Cancelled")
    elif selected_item is not None:
        # msgbox(f"You selected: {selected_item}", "Selected Item")
        # if thinwalls:
        perf_selecionado = list(
            filter(lambda x: x["name"] == selected_item, configuracoes.lista_programas)
        )[0]
        d_ext = perf_selecionado["bead_diameter"]
        frst_d_ext = perf_selecionado["bead_diameter_first_layer"]
        sob_ext_per = perf_selecionado["bead_superposition"]
        name_prog = perf_selecionado["name"]
        return float(d_ext), float(frst_d_ext), float(sob_ext_per), name_prog
    else:
        msgbox("No selection made.", "Cancelled")
