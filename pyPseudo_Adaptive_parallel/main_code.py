# main_code.py

import os
import io
import sys
import shutil
import time
import psutil
import yaml
import argparse
import plot_VT
import torch
import numpy as np 
import matplotlib.pyplot as plt
import multiprocessing

import field_read_write as frw 
from load_data import load_data
from forecasting_and_uq import forecasting_and_uq
from SensorsLCSVD import lcsvd_sensors

# Change the device in nn_lstm.py 
#device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu") 
#torch.set_float32_matmul_precision('high')  # 'medium',  'high'

device = torch.device("cpu") 
num_processes = psutil.cpu_count(logical=False)  # physical cores, not threads
print(f"CPU cores number: {num_processes}")

time_1 = time.time()

CASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# =============================================================================
#  LOAD CONFIG — all hyperparameters come from config.yaml
# =============================================================================

def load_config(path='config.yaml'):
    with open(path, 'r') as f:
        return yaml.safe_load(f)
    
def init_globals_from_config(cfg):
    '''Populate module-level variables from the YAML config.'''
    global device, num_processes
    global case_name, variables, overlap_points
    global VERSION, snap_step, num_preds
    global ce_threshold, te_threshold
    global epochs, loss_threshold, batch_size
    global inp_seq, out_seq, stride, step, val_size
    global model_name, optimizer_name, optimizer_hparams
    global hidden_size, num_layers
    global svd_model, num_modes, num_sensors, RRMSE_criti
    global sensors_dir, saved_models_dir, cfd_dir
 
    device        = torch.device("cpu")
    n_proc_cfg    = cfg['parametros_entorno']['N_PROCESOS']
    num_processes = n_proc_cfg if n_proc_cfg != -1 else psutil.cpu_count(logical=False)
    print(f"CPU cores number: {num_processes}")
 
    caso  = cfg['parametros_caso']
    svd   = cfg['parametros_svd']
    lstm  = cfg['parametros_lstm']
    umb   = cfg['parametros_umbrales']
    rutas = cfg['parametros_rutas']
 
    case_name      = caso['CASE_NAME']
    variables      = caso['VARIABLES']
 
    overlap_points = svd['OVERLAP_POINTS']
    svd_model      = svd['SVD_MODEL']
    num_modes      = svd['NUM_MODES']
    num_sensors    = svd['NUM_SENSORS']
    RRMSE_criti    = svd['RRMSE_CRITI']
 
    VERSION        = lstm['VERSION']
    snap_step      = lstm.get('SNAP_STEP', 3e-3)   
    num_preds      = lstm.get('NUM_PREDS', 100)     
    epochs         = lstm['EPOCHS']
    loss_threshold = lstm['LOSS_THRESHOLD']
    batch_size     = lstm['BATCH_SIZE']
    inp_seq        = lstm['INP_SEQ']
    out_seq        = lstm['OUT_SEQ']
    stride         = lstm['STRIDE']
    step           = lstm['STEP']
    val_size       = lstm['VAL_SIZE']
    model_name     = lstm['MODEL_NAME']
    optimizer_name = lstm['OPTIMIZER_NAME']
    optimizer_hparams = dict(lstm['OPTIMIZER_HPARAMS'])
    hidden_size    = lstm['HIDDEN_SIZE']
    num_layers     = lstm['NUM_LAYERS']
 
    ce_threshold   = float(umb['CE_THRESHOLD'])
    te_threshold   = float(umb['TE_THRESHOLD'])
 
    saved_models_dir = rutas['SAVED_MODELS_DIR']
    sensors_dir      = rutas['SENSORS_DIR']
    cfd_dir_cfg      = rutas.get('CFD_DIR', '')
    cfd_dir          = cfd_dir_cfg if cfd_dir_cfg else CASE_DIR

# =============================================================================
#  FUNCTIONS
# =============================================================================

def read_input_data():
    '''
    Reads the 4 time-window parameters from stdin (sent by the orchestrator).
    Expected format:
        "$START_TIME $END_TRAIN $END_PRED $TIME_STEP_WRITE"
    Returns:
        start           -- start time of the training range
        end_train       -- end time of the training range (= MID_TIME)
        end_pred        -- end time of the prediction range (= END_TIME)
        step_write_pred -- write time step for predictions
    '''
    input_data      = sys.stdin.read().split()
    start           = float(input_data[0])
    end_train       = float(input_data[1])
    end_pred        = float(input_data[2])
    step_write_pred = float(input_data[3])
    return start, end_train, end_pred, step_write_pred


def select_time_folders(start, end_train):
    '''
    Scans the working directory and selects folders whose name is a float
    within the range [start, end_train].
    OpenFOAM stores each snapshot in a folder named after the time
    (e.g. 0, 0.003, 0.006...). The 1e-10 offset avoids floating-point precision errors.
    Returns:
        selected_folders -- chronologically sorted list of folder names
        time_step        -- actual solver Δt, computed from the first two time folders
    '''
    present_dir = cfd_dir
    selected_folders = []
    for item in os.listdir(present_dir):
        item_path = os.path.join(present_dir, item)
        if os.path.isdir(item_path):
            try:
                num = float(item)
                if start - 1e-10 <= num <= end_train + 1e-10:
                    selected_folders.append(item)
            except ValueError:
                continue
    selected_folders = sorted(selected_folders, key=float)
    print("selected_folders", selected_folders)
    time_step = float(selected_folders[1]) - float(selected_folders[0])
    return selected_folders, time_step


def create_prediction_folders(start, end_pred, step_write_pred, time_step):
    '''
    Creates the future time folders where predictions will be written,
    inside a 'predictions/' subdirectory to avoid collisions with existing
    OF simulation folders in the root directory.
    Returns:
        folder_names -- list of paths like 'predictions/1.003'
        folder_index -- list of indices into the prediction tensor
    '''

    predictions_root = os.path.join(CASE_DIR, 'predictions')
    os.makedirs(predictions_root, exist_ok=True)

    folder_names = []
    folder_index = []
    current = start + step_write_pred
    while current <= end_pred + 1e-10:
        folder_name = str("{:.8f}".format(current + 1e-10)).rstrip('0')
        if folder_name.endswith('.'):
            folder_name = folder_name[:-1]
        elif folder_name.endswith('.0'):
            folder_name = folder_name[:-2]
        elif folder_name.endswith('.00'):
            folder_name = folder_name[:-3]
        elif folder_name.endswith('.000'):
            folder_name = folder_name[:-4]
        elif folder_name.endswith('.0000'):
            folder_name = folder_name[:-5]

        folder_path = os.path.join(predictions_root, folder_name)
        folder_names.append(folder_path)
        folder_index.append(int((float(folder_name) - start + 1e-10) // snap_step - 1))
        try:
            os.mkdir(folder_path)
        except FileExistsError:
            pass
        except PermissionError:
            print(f"No permission to create {folder_names[-1]}!")
        current += step_write_pred
    print("**********Successfully create folders**********")
    return folder_names, folder_index


def read_cell_centres():
    '''
    Reads the OpenFOAM file 0/C, which contains the (x, y, z) coordinates
    of the mesh cell centres.
    Computes sorted_indices by ordering cells by (x, y, z) via np.lexsort,
    ensuring all snapshots are processed in the same spatial order so that
    SVD does not mix nodes arbitrarily.
    sorted_indices_back is the inverse permutation, used to restore the original
    OF ordering before writing results back to disk.
    Returns:
        sorted_indices      -- indices that sort cells by (x, y, z)
        sorted_indices_back -- inverse indices to restore the original OF ordering
    '''
    content, raw_bytes = frw.read_foam_file(os.path.join(cfd_dir, "0", "C"))
    is_binary    = frw.detect_binary_format(content)
    cell_centres = frw.parse_internal_field_block(content, is_binary, raw_bytes)
    sorted_indices      = np.lexsort((cell_centres[:, 2], cell_centres[:, 1], cell_centres[:, 0]))
    sorted_indices_back = np.argsort(sorted_indices)
    return sorted_indices, sorted_indices_back


def build_data_tensor(selected_folders, sorted_indices):
    '''
    Reads all snapshots of the fields defined in `variables` from the selected
    OF folders and assembles the data_orig tensor.
    The first snapshot (j=0) is skipped because it is the initial historical reference.
    Scalar fields (e.g. p) are expanded with [..., None] to unify the shape.
    The final tensor has shape:
        data_orig ∈ R^{C x N_cells x K}
    where:
        C       = total number of components (Ux, Uy, Uz, p → C=4)
        N_cells = number of mesh cells
        K       = number of training snapshots
    Cells are reordered according to sorted_indices for spatial consistency.
    Returns:
        data_orig -- PyTorch tensor [C, N_cells, K] in float32
        dim_comp  -- list with the number of components per variable (e.g. [3, 1])
    '''
    print(f"**********Variables considered: {variables}***********")
    data_orig = np.array([])
    dim_comp  = []
    content   = None

    for i in range(len(variables)):
        print(f"************Read data from: {variables[i]}************")
        data_snap = []
        for j in range(len(selected_folders)):
            if j == 0:
                continue
            input_file = os.path.join(cfd_dir, selected_folders[j], variables[i])
            if os.path.exists(input_file):
                content, raw_bytes = frw.read_foam_file(input_file)
                is_binary = frw.detect_binary_format(content)
                data      = frw.parse_internal_field_block(content, is_binary, raw_bytes)
            data_snap.append(data)

        is_scalar = frw.check_scalar_field(content)
        data_snap = np.array(data_snap)
        if is_scalar:
            data_snap = data_snap[..., None]

        data_snap = np.transpose(data_snap, [2, 1, 0])

        if data_orig.size == 0:
            data_orig = data_snap
        else:
            data_orig = np.concatenate((data_orig, data_snap))
            """
            dim 0 --> Ux, Uy, Uz, p
            dim 1 --> space
            dim 2 --> time
            """
        dim_comp.append(data_snap.shape[0])
        del data_snap

    data_orig = torch.tensor(data_orig).to(device).type(torch.float32)
    data_orig = data_orig[:, sorted_indices, :]
    print("data_orig.shape", data_orig.shape)
    print("dim_comp", dim_comp)
    return data_orig, dim_comp


def run_parallel_prediction(data_orig, num_preds, PATH, time_step):
    '''
    Splits data_orig into chunks and distributes them across parallel workers
    via multiprocessing.Pool, calling forecasting_and_uq on each one.
    Two decomposition strategies are used:
        - If num_processes > n_comp: the spatial dimension (dim 1) is also
          subdivided with overlap_points overlap to avoid boundary artefacts.
          Overlapping regions are averaged during reassembly (accumulators/counters).
        - If num_processes <= n_comp: one component per process, processed in
          batches (runs) if there are more components than processes.
    If svd_model == "lcSVD", lcsvd_sensors is called first to compute the
    optimal sensors for each chunk before prediction.
    Returns:
        prediction -- PyTorch tensor [C, N_cells, num_preds] with the predictions
    '''
    num_snap = data_orig.shape[-1]

    ''' ORIGINAL
    train_schedule = {
        'ce':   [[num_snap - 20, num_modes]],
        'te':   [[num_snap, num_modes]],
        'snap': [num_preds - 20, num_preds],
    }
    '''
    ce_holdout = max(inp_seq, int(num_snap * 0.1))   # al menos inp_seq, o 10% de snaps

    train_schedule = {
        'ce':   [[num_snap - ce_holdout, num_modes]],
        'te':   [[num_snap, num_modes]],
        'snap': [num_preds - ce_holdout, num_preds],
    }

    last_train_schedule_ce = {}
    last_train_schedule_te = {}

    prediction = []
    overlap    = overlap_points

    if num_processes > data_orig.shape[0]:
        dim0_chunks     = [data_orig[i].unsqueeze(0) for i in range(data_orig.shape[0])]
        base_sub        = num_processes // data_orig.shape[0]
        sub_chunks_nums = [base_sub] * data_orig.shape[0]
        remainder       = num_processes % data_orig.shape[0]
        for i in range(remainder):
            sub_chunks_nums[-1 - i] += 1

        accumulators = [torch.zeros(*z.shape[:-1], num_preds) for z in dim0_chunks]
        counters     = [torch.zeros(*z.shape[:-1], num_preds) for z in dim0_chunks]

        dim1_chunks = []
        flat_coords = []
        group_sizes = []
        for dim0_idx, dim0_chunk in enumerate(dim0_chunks):
            sub_n = sub_chunks_nums[dim0_idx]
            group_sizes.append(sub_n)
            L    = dim0_chunk.size(1)
            base = L // sub_n
            lengths = [base] * sub_n
            lengths[-1] += L - base * sub_n
            starts = [sum(lengths[:j]) for j in range(sub_n)]
            ends   = [starts[j] + lengths[j] for j in range(sub_n)]
            for s, e in zip(starts, ends):
                s_ov = max(0, s - overlap_points)
                e_ov = min(L, e + overlap_points)
                dim1_chunks.append(dim0_chunk[:, s_ov:e_ov, :])
                flat_coords.append((dim0_idx, s_ov, e_ov))

        if svd_model == "lcSVD":
            args_list_s = [(chunk, num_sensors, num_modes, RRMSE_criti, pid, sensors_dir)
                           for pid, chunk in enumerate(dim1_chunks)]
            with multiprocessing.Pool(processes=len(dim1_chunks)) as pool:
                pool.map(lcsvd_sensors, args_list_s)

        args_list = [
            (chunk, train_schedule, last_train_schedule_ce, last_train_schedule_te,
             num_preds, ce_threshold, te_threshold, PATH, VERSION,
             inp_seq, out_seq, stride, step, batch_size, epochs, loss_threshold,
             model_name, device, optimizer_name, optimizer_hparams,
             hidden_size, num_layers, svd_model, pid, sensors_dir)
            for pid, chunk in enumerate(dim1_chunks)
        ]
        with multiprocessing.Pool(processes=len(dim1_chunks)) as pool:
            results = pool.map(forecasting_and_uq, args_list)

        VT_orig = []
        VT_pred = []
        for (pred_ten_, ce_, num_smps_, VT_o_, VT_p_), (dim0_idx, s, e) in zip(results, flat_coords):
            accumulators[dim0_idx][:, s:e, :] += pred_ten_
            counters[dim0_idx][:, s:e, :]     += 1
            VT_orig.append(VT_o_)
            VT_pred.append(VT_p_)

        merged_tensors = [acc / cnt for acc, cnt in zip(accumulators, counters)]
        prediction.append(torch.cat(merged_tensors, dim=0))

    else:
        num_runs = (data_orig.shape[0] + num_processes - 1) // num_processes

        for run in range(num_runs):
            start_idx      = run * num_processes
            end_idx        = min(start_idx + num_processes, data_orig.shape[0])
            partial        = data_orig[start_idx:end_idx]
            dim0_chunks    = [partial[i].unsqueeze(0) for i in range(partial.shape[0])]
            dim1_chunks    = list(dim0_chunks)

            if svd_model == "lcSVD":
                args_list_s = [(chunk, num_sensors, num_modes, RRMSE_criti, pid + start_idx, sensors_dir)
                               for pid, chunk in enumerate(dim1_chunks)]
                with multiprocessing.Pool(processes=len(dim1_chunks)) as pool:
                    pool.map(lcsvd_sensors, args_list_s)

            args_list = [
                (chunk, train_schedule, last_train_schedule_ce, last_train_schedule_te,
                 num_preds, ce_threshold, te_threshold, PATH, VERSION,
                 inp_seq, out_seq, stride, step, batch_size, epochs, loss_threshold,
                 model_name, device, optimizer_name, optimizer_hparams,
                 hidden_size, num_layers, svd_model, pid + start_idx, sensors_dir)
                for pid, chunk in enumerate(dim1_chunks)
            ]
            with multiprocessing.Pool(processes=len(dim1_chunks)) as pool:
                results = pool.map(forecasting_and_uq, args_list)

            processed_chunks = []
            ce       = []
            num_smps = []
            VT_orig  = []
            VT_pred  = []
            for pred_ten_, ce_, num_smps_, VT_mode_orig_, VT_mode_pred_ in results:
                processed_chunks.append(pred_ten_)
                ce.append(ce_)
                num_smps.append(num_smps_)
                VT_orig.append(VT_mode_orig_)
                VT_pred.append(VT_mode_pred_)

            prediction.append(torch.cat(processed_chunks, dim=0))

    save_path=os.getcwd()
    plot_VT.plot_vt_from_lists(
        VT_orig,
        VT_pred,
        save_dir=os.path.join(save_path, "VT_plots"),
        time_step=time_step,
        snap_step=snap_step
    )

    return torch.cat(prediction, dim=0)


def write_results(prediction, dim_comp, folder_names, folder_index, selected_folders):
    '''
    Writes the prediction tensor to the OpenFOAM time folders.
    For each variable, extracts its components from the tensor using dim_comp,
    reads the reference file from the last training snapshot (to preserve the
    OF header and format), and calls frw.write_internal_field_data for each
    prediction folder.
    Arguments:
        prediction       -- tensor [N_cells, C, num_preds] already reordered and transposed
        dim_comp         -- list with number of components per variable (e.g. [3, 1])
        folder_names     -- list of full paths like './predictions/1.003'
        folder_index     -- list of indices into the prediction tensor
        selected_folders -- training folders (the last one is used as format reference)
    '''

    for i in range(len(variables)):
        if i == 0:
            var_start_id = 0
            var_end_id   = dim_comp[i]
        else:
            var_start_id += dim_comp[i - 1]
            var_end_id   += dim_comp[i]
        print(f"Write {variables[i]}, dim from {var_start_id} to {var_end_id}")

        input_file = os.path.join(cfd_dir, selected_folders[-1], variables[i])
        raw_bytes = None
        if os.path.exists(input_file):
            content, raw_bytes = frw.read_foam_file(input_file)
        is_binary = frw.detect_binary_format(content)

        for mm in range(len(folder_names)):
            frw.write_internal_field_data(
                os.path.join(folder_names[mm], variables[i]),
                prediction[:, var_start_id:var_end_id, folder_index[mm]],
                content,
                is_binary,
                raw_bytes,
            )


def main():
    '''
    Main entry point. Orchestrates the full pipeline in order:
        1. Read time-window parameters from stdin
        2. Select OF folders in the training range
        3. Create future time folders for predictions
        4. Read cell centres and compute spatial sorting indices
        5. Build the data tensor data_orig [C, N_cells, K]
        6. Build the LSTM checkpoint PATH
        7. Launch parallel prediction
        8. Reorder tensor to original OF ordering and transpose
        9. Write results to disk
    '''
    global snap_step, num_preds
 
    # 1. Read parameters from stdin
    start, end_train, end_pred, step_write_pred = read_input_data()
    snap_step = step_write_pred
    num_preds = int(round((end_pred - end_train) / snap_step))
 
    # 2. Select OF training folders
    selected_folders, time_step = select_time_folders(start, end_train)
 
    # 3. Create prediction folders
    folder_names, folder_index = create_prediction_folders(
        end_train, end_pred, step_write_pred, time_step
    )
 
    # 4. Read cell centres and spatial sorting indices
    sorted_indices, sorted_indices_back = read_cell_centres()
 
    # 5. Build data tensor
    data_orig, dim_comp = build_data_tensor(selected_folders, sorted_indices)
 
    # 6. Checkpoint PATH
    PATH = (f"{saved_models_dir}/"
            f"{case_name}_{snap_step}_{epochs}_{num_preds}_{num_modes}_saved_models")
 
    # 7. Parallel prediction
    prediction = run_parallel_prediction(data_orig, num_preds, PATH, time_step)
 
    # 8. Reorder and transpose to original OF ordering
    prediction = prediction[:, sorted_indices_back, :]
    prediction = prediction.permute(1, 0, 2)
    print("prediction.shape:", prediction.shape)
 
    # 9. Write results
    write_results(prediction, dim_comp, folder_names, folder_index, selected_folders)


# =============================================================================
#  ENTRY POINT
# =============================================================================

if __name__ == '__main__':
    multiprocessing.set_start_method('spawn')

    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.yaml')
    args_cli = parser.parse_args()
 
    with open(args_cli.config, 'r') as f:
        cfg = yaml.safe_load(f)

    init_globals_from_config(cfg)
 
    solo_python = cfg['parametros_entorno']['SOLO_PYTHON']
 
    if solo_python:
        # CFD already done — read time window from yaml and run ML prediction only
        flujo     = cfg['parametros_flujo']
        snap_step = float(flujo['TIME_STEP_WRITE_PY'])
        num_preds = int(round((float(flujo['END_TIME_SP']) - float(flujo['MID_TIME_SP'])) / snap_step))

        stdin_str = (f"{flujo['START_TIME_SP']} "
                     f"{flujo['MID_TIME_SP']} "
                     f"{flujo['END_TIME_SP']} "
                     f"{snap_step}")
        sys.stdin = io.StringIO(stdin_str)
        main()
    else:
        # Full coupled mode — parameters come from stdin (sent by pyOrchest.py)
        main()

time_2 = time.time()
print(f"Time elapsed - {time_2 - time_1} seconds.")