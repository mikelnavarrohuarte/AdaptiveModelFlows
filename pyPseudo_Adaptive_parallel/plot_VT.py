import os
import torch
import matplotlib.pyplot as plt
import numpy as np

def plot_vt_from_lists(VT_orig, VT_pred, save_dir, time_step, snap_step):

    os.makedirs(save_dir, exist_ok=True)
    print("##########################\nStarting Plots\n##########################")
    for i, (VT_o, VT_p) in enumerate(zip(VT_orig, VT_pred)):
        VT_o = VT_o.detach().cpu()
        VT_p = VT_p.detach().cpu()

        VT_o_np = VT_o.numpy()
        VT_p_np = VT_p.numpy()

        n_orig = VT_o_np.shape[1]
        n_pred = VT_p_np.shape[1]

        t_orig = time_step * np.arange(n_orig)
        t_pred_start = t_orig[-1] + snap_step
        t_pred = t_pred_start + snap_step * np.arange(n_pred)

        proc_dir = os.path.join(save_dir, f"processor_{i:03d}")
        os.makedirs(proc_dir, exist_ok=True)

        for mode in range(VT_o_np.shape[0]):
            plt.figure(figsize=(10, 4))

            plt.plot(t_orig, VT_o_np[mode], label="VT of simulation")
            plt.plot(t_pred, VT_p_np[mode], label="VT of prediction")
            plt.axvline(t_pred_start, linestyle="--", label="Start of prediction")

            plt.title(f"Processor {i} - Mode {mode}")
            plt.xlabel("Time (s)")
            plt.ylabel("Mode value")
            plt.legend()
            plt.grid()

            plt.savefig(os.path.join(proc_dir, f"mode_{mode:03d}.png"))
            plt.close()