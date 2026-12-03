"""Frozen-training-compatible 239-feature construction for a single reaction.
No training, refitting, or voltage prediction happens in this module.
Requires numpy and pymatgen. Use only trusted elemental tables.
"""
from pathlib import Path
import numpy as np
from pymatgen.core import Composition, Element, Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler

TABLE_DIR = Path(__file__).resolve().parent / 'element_data'
COLUMNS = [
    'AtimicNumber','AtomicVolume','AtomicWeight','BCCefflatcnt','BCCenergydiff',
    'BCCfermi','BCCmagmom','BCCvolume_pa','BCCvolume_padiff','BoilingT',
    'ColumnNumber','CovalentRadius','Density','FirstIonizationEnergy','GSbandgap',
    'GSefflatcnt','GSestBCClatcnt','GSestFCClatcnt','GSmagmom','GSvolume_pa',
    'HeatCapacityMass','HeatCapacityMolar','ICSDVolume','IsAlkali','IsDBlock',
    'IsFBlock','IsMetal','IsMetalloid','IsNonmetal','MendeleevNumber',
    'NUnfilled','NValance','NdUnfilled','NdValence','NfUnfilled','NfValence',
    'NpUnfilled','NpValence','NsUnfilled','NsValence','OxidationStates',
    'Polarizability','RowNumber','SpaceGroupNumber'
]
IONS = ['Li','Ca','Cs','Rb','K','Y','Na','Al','Zn','Mg']
CRYSTALS = ['triclinic','monoclinic','orthorhombic','tetragonal','trigonal','hexagonal','cubic']
SG_RANGES = [(1,2),(3,15),(16,74),(75,142),(143,167),(168,194),(195,230)]

def _tables():
    data={}
    for column in COLUMNS:
        if column=='OxidationStates':
            data[column]=None
            continue
        lines=(TABLE_DIR/f'{column}.table').read_text().splitlines()
        data[column]=[float(line.strip()) if line.strip() not in ('','Missing') else 0. for line in lines]
    return data

TABLES=_tables()

def formula_features(formula):
    """Replicates source script's 44- or 88-element vector exactly."""
    comp=Composition(formula)
    if len(comp)==1:
        element=comp.elements[0]
        return np.array([TABLES[col][element.number-1] if col!='OxidationStates' else 0 for col in COLUMNS],dtype=float)
    weighted=np.zeros(44)
    dev=np.zeros(44)
    reduced=comp.to_reduced_dict  # match frozen extractor's reduction
    total=sum(reduced.values())
    for i,column in enumerate(COLUMNS):
        if column=='OxidationStates': continue
        mean=sum(TABLES[column][Element(symbol).number-1]*ratio for symbol,ratio in reduced.items())/total
        weighted[i]=mean
        dev[i]=sum(abs(TABLES[column][Element(symbol).number-1]-mean)*ratio for symbol,ratio in reduced.items())/total
    return np.concatenate((weighted,dev))

def _padded_formula_features(formula):
    vals=formula_features(formula)
    if len(vals)==44: vals=np.concatenate((vals,np.zeros(44)))
    if len(vals)!=88:raise AssertionError('Expected 88 composition features')
    return vals

def crystal_system_from_group(number):
    number=int(number)
    if number<1 or number>230:raise ValueError('Space group must be from 1 through 230')
    for system, (lo,hi) in zip(CRYSTALS,SG_RANGES):
        if lo<=number<=hi:return system
    raise ValueError('Unrecognized space group')

def from_manual(ion,charged_formula,discharged_formula,space_group,crystal_system=None):
    """Use trusted/user-declared symmetry. No claim of structural verification."""
    if ion not in IONS:raise ValueError(f'Unsupported working-ion encoding: {ion}')
    sg=int(space_group)
    system=crystal_system_from_group(sg)
    if crystal_system is not None and crystal_system.lower()!=system:
        raise ValueError(f'Space group {sg} belongs to {system}, not {crystal_system}')
    ion_onehot=np.zeros(10);ion_onehot[IONS.index(ion)]=1
    symmetry=np.zeros(7);symmetry[CRYSTALS.index(system)]=1
    ion_fraction=Composition(discharged_formula).get_atomic_fraction(Element(ion))
    result=np.concatenate((np.array([sg]),symmetry,ion_onehot,np.array([ion_fraction]),
       _padded_formula_features(charged_formula),_padded_formula_features(discharged_formula),formula_features(ion)))
    if len(result)!=239 or not np.isfinite(result).all():raise ValueError('Invalid 239-feature vector')
    return result

def from_cif(ion,charged_cif_text,discharged_formula,charged_formula=None):
    """Charged CIF supplies formula/symmetry; discharged composition is user-supplied."""
    if len(charged_cif_text)>2_000_000:raise ValueError('CIF exceeds 2 MB text limit')
    structure=Structure.from_str(charged_cif_text,fmt='cif')
    if charged_formula is not None and Composition(charged_formula).reduced_composition!=structure.composition.reduced_composition:
        raise ValueError('Charged CIF composition disagrees with entered charged formula')
    symmetry=SpacegroupAnalyzer(structure)
    return from_manual(ion,structure.formula,discharged_formula,symmetry.get_space_group_number(),symmetry.get_crystal_system())

def from_structure(ion,charged_structure,discharged_formula):
    """For local catalog or external provider; charged_structure is pymatgen Structure."""
    symmetry=SpacegroupAnalyzer(charged_structure)
    return from_manual(ion,charged_structure.formula,discharged_formula,symmetry.get_space_group_number(),symmetry.get_crystal_system())

FEATURE_NAMES=[f'feat_{i}' for i in range(1,240)]


class PhysicsRedoxPreprocessor(BaseEstimator, TransformerMixin):
    """Drop-in preprocessor for Tuned_Mixed_DNN_Full (accepts exact 239 features)."""

    def __init__(self, onehot_weight=0.25, ion_phys_weight=1.35, clip_z=6.0):
        self.onehot_weight = onehot_weight
        self.ion_phys_weight = ion_phys_weight
        self.clip_z = clip_z

    def _build_features(self, X):
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[1] != 239:
            raise ValueError(f"Expected 239 features, got {arr.shape[1]}")

        base = arr.copy()
        base[:, 8:18] *= self.onehot_weight
        base[:, 195:239] *= self.ion_phys_weight

        ion_frac = arr[:, 18:19]
        chg_mean = arr[:, 19:63]
        chg_dev = arr[:, 63:107]
        dis_mean = arr[:, 107:151]
        dis_dev = arr[:, 151:195]
        ion_prop = arr[:, 195:239]

        delta_redox = dis_mean - chg_mean
        delta_dev = dis_dev - chg_dev
        host_ion_gap = chg_mean - ion_prop
        weighted_delta = delta_redox * ion_frac
        denom = np.maximum(np.abs(chg_mean), 0.25)
        rel_shift = np.clip(delta_redox / denom, -3.0, 3.0)

        raw = np.hstack([base, delta_redox, delta_dev, host_ion_gap, weighted_delta, rel_shift])
        return np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)

    def fit(self, X, y=None):
        F = self._build_features(X)
        self.vt_ = VarianceThreshold(threshold=1e-8)
        F_vt = self.vt_.fit_transform(F)
        self.scaler_ = StandardScaler()
        self.scaler_.fit(F_vt)
        return self

    def transform(self, X):
        F = self._build_features(X)
        F_vt = self.vt_.transform(F)
        Z = self.scaler_.transform(F_vt)
        return self.clip_z * np.tanh(Z / self.clip_z)