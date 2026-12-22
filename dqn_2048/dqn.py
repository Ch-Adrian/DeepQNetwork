from functools import partial

import haiku as hk
import jax.numpy as jnp
import optax
from jax import jit, lax, random, value_and_grad, vmap, debug
import numpy as np
import random as rand
from base_agent import BaseAgent

BATCH_SIZE = 32

class DQN(BaseAgent):
    def __init__(self, model: hk.Transformed, gamma: float) -> None:
        super(DQN, self).__init__(gamma)
        self.model = model

    @partial(jit, static_argnums=(0))
    def act(self, key: random.PRNGKey, online_net_params: dict, state: jnp.ndarray, epsilon: float):
        def _arbitrary_action(subkey):
            return random.choice(subkey, jnp.where(state.action_mask, size=4)[0])

        def _forward_pass(_):
            q_values = self.model.apply(online_net_params, None, jnp.resize(state.board, (16,)))[0]
            result = jnp.argmax(jnp.where(state.action_mask, q_values, -jnp.inf))
            return result

        explore = random.uniform(key) < epsilon
        key, subkey = random.split(key)
        action = lax.cond(explore, _arbitrary_action, _forward_pass, operand=subkey)
        return action, subkey

    @partial(jit, static_argnames=("self", "optimizer"))
    def update(
        self,
        net_params: dict,
        target_net_params: dict,
        optimizer: optax.GradientTransformation,
        optimizer_state: jnp.ndarray,
        experiences: dict[str : jnp.ndarray],
    ):
        @jit
        def _batch_loss_fn(
            net_params: dict,
            target_net_params: dict,
            states: jnp.ndarray,
            action_masks: jnp.ndarray,
            actions: jnp.ndarray,
            rewards: jnp.ndarray,
            next_states: jnp.ndarray,
            new_action_masks: jnp.ndarray,
            dones: jnp.ndarray,
        ):
            @partial(vmap, in_axes=(None, None, 0, 0, 0, 0, 0, 0))
            def _loss_fn(net_params, target_net_params, state, action, reward, next_state, new_action_mask, done):
                target = reward + (1 - done) * self.gamma * jnp.max(
                    jnp.where(new_action_mask, self.model.apply(target_net_params, None, next_state)[0], -jnp.inf)
                )
                prediction = self.model.apply(net_params, None, state)[0][action]
                return jnp.square(target - prediction)

            loss = _loss_fn(net_params, target_net_params, states, actions, rewards, next_states, new_action_masks, dones)
            mse = jnp.mean(loss)
            return mse

        loss, grads = value_and_grad(_batch_loss_fn)(net_params, target_net_params, **experiences)
        updates, optimizer_state = optimizer.update(grads, optimizer_state)
        net_params = optax.apply_updates(net_params, updates)
        return net_params, optimizer_state, loss

    @partial(jit, static_argnums=(0))
    def batch_act(self, keys, net_params: dict, state: jnp.ndarray, epsilon: float):
        return vmap(DQN.act, in_axes=(0, None, 0, None))(keys, net_params, state, epsilon)
