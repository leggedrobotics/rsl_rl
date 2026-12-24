# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Neural models for the learning algorithm."""

from .cnn_model import CNNModel, QCNNModel
from .gated_deltanet_model import GatedDeltaNetModel
from .mlp_model import MLPModel, QMLPModel
from .mlp_model_equivariant import EquivariantMLPModel
from .rnn_model import RNNModel
from .supermimic_actor import SuperMimicActor

__all__ = [
    "CNNModel",
    "EquivariantMLPModel",
    "GatedDeltaNetModel",
    "MLPModel",
    "QCNNModel",
    "QMLPModel",
    "RNNModel",
    "SuperMimicActor",
]
