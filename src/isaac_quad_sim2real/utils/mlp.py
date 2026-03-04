# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
Multi-Layer Perceptron (MLP) implementation using JAX/Flax.

This module provides MLP implementations for neural network policies.
Adapted from Aquila project for use in AgileFlight.
"""

from typing import Union

import jax
import jax.numpy as jnp
from flax import linen as nn


class MLP(nn.Module):
    """
    Multi-Layer Perceptron.

    Example creating a 2-layer MLP with 2 input features, 3 hidden units,
    and 1 output unit, and weights initialized with small variance scaling.
    Note that the bias is always initialized with zeros.

    Example:
        >>> network = MLP([2, 3, 1])
        >>> key = jax.random.key(0)
        >>> key0, key1, key2 = jax.random.split(key, 3)
        >>> x_rand = jax.random.normal(key0, (2,))
        >>> params = network.init(key1, x_rand)

    Using the MLP:
        >>> x = jnp.zeros(2)
        >>> y = network.apply(params, x)
    
    Attributes:
        feature_list: List of feature sizes for each layer (including input and output)
        nonlinearity: Activation function to use between layers (default: relu)
        initial_scale: Scale for weight initialization (default: 1.0)
        action_bias: Bias to add to the output before tanh activation (default: 0.0)
    """

    feature_list: list
    nonlinearity: callable = nn.relu
    initial_scale: float = 1.0
    action_bias: Union[float, jnp.ndarray] = 0.0

    @nn.compact
    def __call__(self, x):
        """Forward pass through the MLP.
        
        Args:
            x: Input array of shape (input_features,) or (batch_size, input_features)
            
        Returns:
            Output array after passing through all layers with tanh activation
        """
        # Define the forward pass through hidden layers
        for feature in self.feature_list[1:-1]:
            x = nn.Dense(
                feature,
                kernel_init=nn.initializers.variance_scaling(
                    self.initial_scale, mode="fan_avg", distribution="normal"
                ),
                bias_init=nn.initializers.zeros,
            )(x)
            x = self.nonlinearity(x)
        
        # Output layer
        x = nn.Dense(
            self.feature_list[-1],
            kernel_init=nn.initializers.variance_scaling(
                self.initial_scale, mode="fan_avg", distribution="normal"
            ),
            bias_init=nn.initializers.zeros,
        )(x)
        
        # Apply tanh activation with optional bias
        return jnp.tanh(x + self.action_bias)

    def initialize(self, key):
        """
        Initialize the model with random weights. Shorthand for `init`.
        
        Args:
            key: JAX random key
            
        Returns:
            Initial parameters dictionary
        """
        x_rand = jax.random.normal(key, (self.feature_list[0],))
        return self.init(key, x_rand)


class OrthogonalMLP(MLP):
    """
    MLP with orthogonal weight initialization.
    
    This variant uses orthogonal initialization for weights, which can help
    with training stability in some cases.
    """
    
    @nn.compact
    def __call__(self, x):
        """Forward pass with orthogonal initialization."""
        # Define the forward pass through hidden layers
        for feature in self.feature_list[1:-1]:
            x = nn.Dense(
                feature,
                kernel_init=nn.initializers.orthogonal(
                    scale=self.initial_scale
                ),
                bias_init=nn.initializers.zeros,
            )(x)
            x = self.nonlinearity(x)
        
        # Output layer
        x = nn.Dense(
            self.feature_list[-1],
            kernel_init=nn.initializers.orthogonal(scale=self.initial_scale),
            bias_init=nn.initializers.zeros,
        )(x)
        
        # Return output with bias (no tanh for orthogonal variant)
        return x + self.action_bias

