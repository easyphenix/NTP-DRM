











GAS_DB = {
    "CH4": {
        "relative_permittivity": 1.0008,
        "paschen_a": 16.0,
        "paschen_b": 242.0,
        "ionization_energy": 12.6,
        "name": "Methane"
    },
    "CO2": {
        "relative_permittivity": 1.0009,
        "paschen_a": 20.0,
        "paschen_b": 466.0,
        "ionization_energy": 13.77,
        "name": "Carbon Dioxide"
    },
    "N2": {
        "relative_permittivity": 1.0005,
        "paschen_a": 12.0,
        "paschen_b": 342.0,
        "ionization_energy": 15.58,
        "name": "Nitrogen"
    },
    "Ar": {
        "relative_permittivity": 1.0005,
        "paschen_a": 11.5,
        "paschen_b": 176.0,
        "ionization_energy": 15.76,
        "name": "Argon"
    }
}





DIELECTRIC_DB = {
    "Quartz": {
        "relative_permittivity": 3.75,
        "gamma_se": 0.05,
        "description": "Fused Silica"
    },
    "Alumina": {
        "relative_permittivity": 9.0,
        "gamma_se": 0.07,
        "description": "Al2O3 Ceramic"
    },
    "PTFE": {
        "relative_permittivity": 2.1,
        "gamma_se": 0.02,
        "description": "Teflon"
    },
    "PZT": {
        "relative_permittivity": 1000.0,  
        "gamma_se": 0.1,
        "description": "Lead Zirconate Titanate"
    }
}

def get_gas_props(species_name):
    
    if species_name not in GAS_DB:
        raise ValueError(f"Gas '{species_name}' not found in database.")
    return GAS_DB[species_name]

def get_dielectric_props(material_name):
    
    if material_name not in DIELECTRIC_DB:
        raise ValueError(f"Dielectric '{material_name}' not found in database.")
    return DIELECTRIC_DB[material_name]