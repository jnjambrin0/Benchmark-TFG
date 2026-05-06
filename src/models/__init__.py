"""Modelos oficiales del benchmark."""

from src.models.gatv2 import GATv2FlowClassifier
from src.models.hagnn import HAGNN
from src.models.mlp import MLP

__all__ = ["MLP", "GATv2FlowClassifier", "HAGNN"]
