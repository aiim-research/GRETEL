"""An oracle that decides through molecular descriptors, for the molecular datasets (BBBP).

The GCN oracle of BBBP changes class with edits that only work in one place (see the
Recourse ceiling of the narrative paper, scripts/narr_recourse_ceiling.py). This oracle reads
the same graph (atoms, their RDKit columns and the adjacency, no bond orders) but decides
through the textbook drivers of blood-brain barrier permeability computed from it
(src/utils/mol_descriptors.py): polar surface area, hydrogen-bond donors and acceptors, size,
carbons, aromatic atoms, halogens, sulfur, charged atoms, rings and the sp3 fraction of the
carbons. The model is a logistic regression on the standardized descriptors, so the effect of
an edit depends on what it does to the descriptors and not on where in the molecule it
happens, and its coefficients can be read against chemistry.

Trained like the other trainable oracles: on the training split of fold_id (every instance
when fold_id is -1).

    "oracle": {"class": "src.oracle.custom.oracle_mol_descriptors.MolDescriptorOracle",
               "parameters": {"fold_id": 0, "C": 1.0, "class_weight": null}}
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.core.oracle_base import Oracle
from src.utils.mol_descriptors import NAMES, instance_descriptors


class MolDescriptorOracle(Oracle):

    def init(self):
        super().init()
        parameters = self.local_config['parameters']
        self.model = make_pipeline(StandardScaler(),
                                   LogisticRegression(C=parameters['C'], class_weight=parameters['class_weight'],
                                                      max_iter=5000))

    def _columns(self):
        return self.dataset.node_features_map

    def _vector(self, instance):
        return instance_descriptors(instance, self._columns()).reshape(1, -1)

    def real_fit(self):
        indices = (range(len(self.dataset.instances)) if self.fold_id == -1
                   else self.dataset.get_split_indices(self.fold_id)['train'])
        x = np.vstack([self._vector(self.dataset.get_instance(i)) for i in indices])
        y = np.array([int(self.dataset.get_instance(i).label) for i in indices])
        self.model.fit(x, y)

    def _real_predict(self, data_instance):
        return int(self.model.predict(self._vector(data_instance))[0])

    def _real_predict_proba(self, data_instance):
        return self.model.predict_proba(self._vector(data_instance))[0]

    def coefficients(self):
        """{descriptor: coefficient on the standardized scale} of the trained model, class 1 positive."""
        return dict(zip(NAMES, self.model[-1].coef_[0].tolist()))

    def check_configuration(self):
        super().check_configuration()
        self.local_config['parameters']['C'] = self.local_config['parameters'].get('C', 1.0)
        self.local_config['parameters']['class_weight'] = self.local_config['parameters'].get('class_weight', None)
