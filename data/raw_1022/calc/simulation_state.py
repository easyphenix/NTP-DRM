






import time
import uuid
import json
import os
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Any
import numpy as np


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer): return int(obj)
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        return super(NumpyEncoder, self).default(obj)


@dataclass
class SimulationState:
    
    run_id: str = ""
    timestamp: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S"))
    paths: Dict[str, str] = field(default_factory=lambda: {"history_path": "", "config_path": ""})

    
    config: Dict[str, Any] = field(default_factory=lambda: {
        "power_params": {}, "geometry_params": {}, "gas_params": {},
        "dielectric_params": {}, "operating_params": {},
        "model_params": {
            "cross_section_path": "CROSS_SECTION_DRM.dat",
            "mechanism_path": "MECH_DRM_TEMP.yaml",
            "solver_mode": "BOLOS",
            "mesh_config": {"n_left": 10, "n_bulk": 1, "n_right": 10},
            "calibration": {"base_field_factor": 0.3, "cathode_drop_ratio": 0.8, "sheath_width_coeff": 0.5},
            "coupledloop_params": {"temp_mech_path": "MECH_DRM_TEMP.yaml", "n_coupling": 30, "dt_internal": 1e-3}
        }
    })

    
    discharge_result: Dict[str, Any] = field(default_factory=dict)

    
    plasma_data: Dict[str, Any] = field(default_factory=dict)
    
    
    
    
    
    
    
    
    
    
    
    
    

    chem_result: Dict[str, Any] = field(default_factory=dict)

    def generate_run_id(self):
        try:
            v = self.config['power_params']['voltage_peak'] / 1000
            f = self.config['power_params']['frequency'] / 1000
            gas_comp = self.config['gas_params']['composition']
            gas_tag = "Gas"
            if gas_comp:
                sorted_items = sorted(gas_comp.items(), key=lambda x: x[1], reverse=True)
                gas_tag = "_".join([f"{k}{v:g}" for k, v in sorted_items])
            self.run_id = f"V{v:g}_F{f:g}_{gas_tag}_{str(uuid.uuid4())[:4]}"
        except:
            self.run_id = f"Run_{int(time.time())}"

    def save(self, base_folder="dataset"):
        if not self.run_id: self.generate_run_id()
        folder = os.path.join(base_folder, time.strftime("%Y%m%d"), self.run_id)
        os.makedirs(folder, exist_ok=True)

        self.paths['config_path'] = os.path.join(folder, "config_result.json")
        self.paths['history_path'] = os.path.join(folder, "history.parquet")

        with open(self.paths['config_path'], 'w', encoding='utf-8') as f:
            json.dump(asdict(self), f, indent=4, cls=NumpyEncoder)
        print(f"  [Save] Config saved to {self.paths['config_path']}")