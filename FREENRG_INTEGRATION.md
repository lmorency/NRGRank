# FreeNRG Integration

This branch adds the FreeNRG unified free energy framework that bridges
FlexAID-deltaS entropy-aware docking with NRGRank virtual screening.

## FreeNRG Repository

The FreeNRG Python package is maintained at:
https://github.com/lmorency/FreeNRG

## What FreeNRG Provides for NRGRank

FreeNRG extends NRGRank's contact-fraction scoring with rigorous
thermodynamic analysis:

- **StatMechEngine** - Partition functions, Boltzmann analysis, WHAM, TI
- **ShannonThermoStack** - Shannon configurational entropy from screening ensembles
- **TorsionalENM** - Protein backbone flexibility estimation
- **NRGRankBridge** - Direct Python wrapper around NRGRank functions
- **Unified Pipeline** - deltaG = deltaH - T*deltaS from NRGRank scores

## Usage with NRGRank

```python
from freenrg.pipeline import FreeNRGPipeline, FreeNRGConfig, DockingMode

config = FreeNRGConfig(
    mode=DockingMode.NRGRANK,
    target_mol2="protein.mol2",
    binding_site_pdb="site.pdb",
    ligand_mol2="library.mol2",
)

pipeline = FreeNRGPipeline()
result = pipeline.run(config)
for name, score in sorted(result.molecule_scores.items(), key=lambda x: x[1])[:10]:
    print(f"{name}: {score:.2f}")
print(f"deltaG = {result.delta_G:.2f} kcal/mol")
```

## Install

```bash
pip install freenrg[nrgrank]
```
