import os
import sys
import re
import time
import glob
import subprocess
import yaml



def find_openfoam_bashrc():
    """Encuentra el archivo bashrc de OpenFOAM más reciente."""
    paths = glob.glob("/opt/openfoam*/etc/bashrc")
    if not paths:
        print("ERROR: No OpenFOAM installation found.")
        sys.exit(1)
    # Ordena alfanuméricamente y coge el último
    paths.sort()
    return paths[-1]


def run_cmd(cmd, of_bashrc=None, input_text=None):
    """
    Execute a thread on terminal, if is a Openfoam comand it load the enviroment first

    Args:
       cmd: Command you want to execute
       of_bashrc: Path of the OF enviroment 

    """
    if of_bashrc:
        # OpenFOAM necesita que se haga 'source' antes del comando
        full_cmd = f"source {of_bashrc} && {cmd}"
    else:
        full_cmd = cmd

    # Ejecutamos usando el intérprete bash
    result = subprocess.run(
        full_cmd, 
        shell=True, 
        executable="/bin/bash", 
        input=input_text, 
        text=True, 
        capture_output=True
    )
    
    if result.returncode != 0:
        print(f"ERROR ejecutando: {cmd}")
        print(result.stderr)
        sys.exit(1) 
    return result.stdout.strip()



def set_foam_dictionary(filepath: str , entry: str, value, of_bashrc: str):
    """
    Modify a OF dictionary launching a thread with the native tool foamDictionary

    Args
       filepath (String): Path of the file to be modified
       entry (String): Entry of the dict you want to modify
       value (String, Int or Bool): New value of the entry
       of_bashrc (String): Path where the enviroment of OF is saved, needed to execute the subprocess
    """

    comando = f"foamDictionary {filepath} -entry {entry} -set {value}" 
    run_cmd(comando, of_bashrc)

def read_foam_dictionary(filepath: str , entry: str, of_bashrc: str):
    """
    Read a OF dictionary launching a thread with the native tool foamDictionary

    Args
       filepath (String): Path of the file to be read
       entry (String): Entry of the dict you want to read
       of_bashrc (String): Path where the enviroment of OF is saved, needed to execute the subprocess
    """

    comando = f"foamDictionary {filepath} -entry {entry} -value" 
    
    print(f"Readinf the {entry} of {filepath}")
    return run_cmd(comando, of_bashrc)


def get_latest_time_dir():
    """
    Search for the latest time folder in the current directoy

    Output: 
        The folder with the maximum pure number
    """
    dirs = [d for d in os.listdir('.') if os.path.isdir(d)]
    time_dirs = []
    for d in dirs:
        try:
            time_dirs.append(float(d))
        except ValueError:
            pass # If its not a number
    
    if not time_dirs:
        return None
    return max(time_dirs)

def setup_OF_enviroment(config):
    """
    Setting the OF enviroment

    Args:
        - config: Dictionary with experiment parameters from YAML
    Output:
        - of_bashrc: OF version especified in YAML or latest if didn't
        - physical_cores; Number of threads supported to simulate CFD or training the model. If not specified in YAML, searched in computter
    """

    of_bashrc = config["parametros_entorno"]["ENV_OF"]
    if(of_bashrc=="NULL"):
        of_bashrc = find_openfoam_bashrc()
    print(f"OF enviroment {of_bashrc}")
    physical_cores = config["parametros_entorno"]["N_PROCESOS"]
    if physical_cores == -1:
        lscpu_output = run_cmd("lscpu -p=Core,Socket | grep -v '^#' | sort -u | wc -l")
        physical_cores = int(lscpu_output)
    
    if(read_foam_dictionary("system/decomposeParDict","numberOfSubdomains",of_bashrc)!=physical_cores):
        set_foam_dictionary("system/decomposeParDict","numberOfSubdomains",physical_cores,of_bashrc)
    print(f"{physical_cores} cores")
    return of_bashrc,physical_cores

def initialize_mesh_centers(config,of_bashrc):
    """"
    Launchs a subprocess that creates the file C with the mesh centers in case we are using it to train the model 
    """

    if not config["parametros_flujo"]["CELL_CENTERS"]:
        run_cmd("postProcess -func 'writeCellCentres' -time 0", of_bashrc)


def calculate_time_step(iteration: int, config):
    """
    Calculates the time step (when start simulating with OF and when start predicting with DL) depending on the iteration of the bucle and the simulations parameters

    Args: 
        - iteration: How many rounds of OF + DL had been done
        - config: Dictionary with the parameters of the experiment
    Output: 
        - "start_time" : Time stamp where the OF should start simulating
        - "mid_time": Time stamp where the simulation ends and the prediction begins
        - "end_time" : Time stamp where the prediction ends 
    """

    if iteration == 1:
        start_time = config["parametros_flujo"]["INITIAL_TIME"]
    else:
        start_time = get_latest_time_dir()- config["parametros_flujo"]["TIME_AHEAD"]
        if start_time<0.0:
            start_time =0.0
    mid_time = start_time + config["parametros_flujo"]["TIME_PERIOD_OF"]
    end_time = start_time + config["parametros_flujo"]["TIME_PERIOD_OF"] + config["parametros_flujo"]["TIME_PERIOD_PY"]
    return start_time,mid_time,end_time


def configure_OF_dictionaries(config, start_time, mid_time,of_bashrc):
    """
    Adapting the files of OF to the current iteration of the experiment
    """
    
    if read_foam_dictionary("system/controlDict","startFrom",of_bashrc)!= "startTime" :                   
        set_foam_dictionary("system/controlDict","startFrom","startTime",of_bashrc)
                  
    set_foam_dictionary("system/controlDict","startTime",f"{start_time}",of_bashrc)
               
    set_foam_dictionary("system/controlDict","endTime",f"{mid_time}",of_bashrc)
        
    if read_foam_dictionary("system/controlDict","writeControl",of_bashrc)!= "runTime" :                   
        set_foam_dictionary("system/controlDict","writeControl","runTime",of_bashrc)     

    if read_foam_dictionary("system/controlDict","writeInterval",of_bashrc)!= f"{config['parametros_flujo']['TIME_STEP_WRITE_OF']}":                   
        set_foam_dictionary("system/controlDict","writeInterval",f"{config['parametros_flujo']['TIME_STEP_WRITE_OF']}",of_bashrc)
    
    if read_foam_dictionary("system/controlDict","writeFormat",of_bashrc)!= "ascii":                   
        set_foam_dictionary("system/controlDict","writeFormat","ascii",of_bashrc)

def setup_python_enviroment(config):
    entorno_python = config["parametros_entorno"].get("ENV_CONDA") or sys.executable
    if  entorno_python is None:
        entorno_python = sys.executable
    return entorno_python

def run_cfd_simulation(physical_cores,start_time,mid_time, solver,of_bashrc):
    """
    Running CFD simulation with all the previous parameters
    """

    ##Deleting previouse processor files
    run_cmd("rm -rf processor*")

    print(f"Starting OpenFOAM MPIRUN with {physical_cores} processes")
    log_file = f"log_OF_{start_time}_{mid_time}.txt"
    run_cmd(f"mpirun -np {physical_cores} {solver} -parallel > {log_file} 2>&1", of_bashrc)
    print("Ejecutando reconstructPar...")
    run_cmd("reconstructPar", of_bashrc)
    run_cmd("rm -rf processor*")

def complete_experiment(config):
    of_bashrc, physical_cores = setup_OF_enviroment(config)
    
    solver = read_foam_dictionary("system/controlDict","application",of_bashrc)
    
    initialize_mesh_centers(config,of_bashrc)

    for iteration in range(1, config["parametros_flujo"]["NUM_ITERATIONS"]+ 1):
        print(f"\n--- Adaptive round {iteration} ---")
        start_time,mid_time,end_time = calculate_time_step(iteration,config)
    
        print(f"Starting adaptive iteration {iteration}, From {start_time:.2f}s to {end_time:.2f}s...")
        t_start_of = time.time()
        print(f"Running OpenFOAM from {start_time:.2f}s to {mid_time:.2f}s...")
        
        configure_OF_dictionaries(config,start_time,mid_time,of_bashrc)

        run_cfd_simulation(physical_cores,start_time,mid_time,solver,of_bashrc)
        t_end_of = time.time()
        print(f"Time taken for OpenFOAM in loop {iteration}: {t_end_of - t_start_of:.2f} seconds")

        
        t_start_py = time.time()
        print("Starting prediction...")
        
        entorno_python = setup_python_enviroment(config)
        python_input = f"{start_time} {mid_time} {end_time} {config['parametros_flujo']['TIME_STEP_WRITE_PY']}\n"
        config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.yaml")
        main_code_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "main_code.py")
        ml_cmd = f"{entorno_python} -u {main_code_path} --config {config_path} > log_py_{mid_time}_{end_time}.txt 2>&1"

        run_cmd(ml_cmd, input_text=python_input)

        t_end_py = time.time()
        print(f"Time taken for python calculation in loop {iteration}: {t_end_py - t_start_py:.2f} seconds")

    print("\nAll iterations completed successfully!")

def only_python(config):
    for iteration in range(1, config["parametros_flujo"]["NUM_ITERATIONS"]+ 1):
        start_time,mid_time,end_time = calculate_time_step(iteration,config)

        t_start_py = time.time()
        print("Starting prediction...")
        
        entorno_python = setup_python_enviroment(config)
        python_input = f"{start_time} {mid_time} {end_time} {config['parametros_flujo']['TIME_STEP_WRITE_PY']}\n"
        config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.yaml")
        main_code_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "main_code.py")
        ml_cmd = f"{entorno_python} -u {main_code_path} --config {config_path} > log_py_{mid_time}_{end_time}.txt 2>&1"

        run_cmd(ml_cmd, input_text=python_input)

        t_end_py = time.time()
        print(f"Time taken for python calculation in loop {iteration}: {t_end_py - t_start_py:.2f} seconds")

    print("\nAll iterations completed successfully!")
    
def main():
    config_path = os.path.join(os.path.dirname(__file__), "..", "config.yaml")
    with open(config_path, "r") as file:
        config = yaml.safe_load(file)
 
    if not config["parametros_entorno"]["SOLO_PYTHON"]:
        complete_experiment(config)
    else:
        only_python(config)


if __name__ == "__main__":
    main()

