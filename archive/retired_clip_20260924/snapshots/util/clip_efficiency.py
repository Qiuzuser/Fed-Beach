"""Lightweight parameter, communication, and CUDA-memory accounting.

``CLIPEfficiencyTracker`` is intentionally independent of the training loop. A
caller brackets each client train with ``track_client_cuda`` (or begin/end),
and calls ``complete_round`` only after a successful server aggregation.

Algorithms may override payload accounting with
``clip_efficiency_payload(client_id)``, returning ``(upload, download)`` or a
mapping with ``upload`` and ``download`` entries. Payload entries may be
Tensors, nested containers of Tensors, or non-negative integer byte counts.
Extra client-owned parameters can be reported by
``clip_efficiency_extra_parameters(client_id)`` as ``(trainable, total)``.
"""

from contextlib import contextmanager
from copy import deepcopy
from collections.abc import Mapping

import torch

from alg.core.comm import shared_parameter_names


class CLIPEfficiencyTracker:
    """Track efficiency metrics for the clients deployed in one FL fold."""

    _STATE_VERSION = 3

    def __init__(self, algorithm, visible_client_ids=None,
                 communication_hook=None, extra_parameter_hook=None):
        self.algorithm = algorithm
        self._communication_hook = communication_hook
        self._extra_parameter_hook = extra_parameter_hook
        self._models = list(getattr(algorithm, 'client_model', ()))
        if not self._models:
            raise ValueError("algorithm.client_model must contain client models")

        self.visible_client_ids = self._visible_clients(visible_client_ids)
        self.completed_rounds = 0
        self.overall_peak_cuda_bytes = 0
        self._unrelated_cuda_bytes = {}
        self._client_stats = {
            client_id: {
                'trainable_params': 0,
                'total_params': 0,
                'upload_bytes': 0,
                'download_bytes': 0,
                'evaluation_upload_bytes': 0,
                'evaluation_download_bytes': 0,
                'last_round_upload_bytes': 0,
                'last_round_download_bytes': 0,
                'peak_cuda_bytes': 0,
            }
            for client_id in self.visible_client_ids
        }
        self.refresh_parameter_counts()

    def _visible_clients(self, visible_client_ids):
        n_clients = len(self._models)
        if visible_client_ids is None:
            weights = getattr(self.algorithm, 'client_weight', None)
            if weights is not None and len(weights) == n_clients:
                visible_client_ids = [
                    i for i, weight in enumerate(weights) if float(weight) > 0.0
                ]
            else:
                unseen = getattr(getattr(self.algorithm, 'args', None),
                                 'unseen_client', -1)
                if unseen is None:
                    unseen = -1
                if not isinstance(unseen, int) or not -1 <= unseen < n_clients:
                    raise ValueError(
                        f"unseen_client must be -1 or in [0, {n_clients - 1}], "
                        f"got {unseen!r}"
                    )
                visible_client_ids = [
                    i for i in range(n_clients) if i != unseen
                ]

        visible = list(visible_client_ids)
        if not visible:
            raise ValueError("at least one visible client is required")
        if len(set(visible)) != len(visible):
            raise ValueError("visible_client_ids must not contain duplicates")
        if any(not isinstance(i, int) or not 0 <= i < n_clients for i in visible):
            raise ValueError(
                f"visible_client_ids must be in [0, {n_clients - 1}]"
            )
        return tuple(visible)

    @staticmethod
    def _parameter_counts(model):
        total = sum(parameter.numel() for parameter in model.parameters())
        trainable = sum(
            parameter.numel() for parameter in model.parameters()
            if parameter.requires_grad
        )
        return int(trainable), int(total)

    def _extra_parameter_counts(self, client_id):
        hook = self._extra_parameter_hook
        if hook is not None:
            value = hook(self.algorithm, client_id)
        else:
            hook = getattr(
                self.algorithm, 'clip_efficiency_extra_parameters', None)
            value = hook(client_id) if hook is not None else None

        if value is None:
            return 0, 0
        if isinstance(value, Mapping):
            trainable = value.get('trainable', value.get('trainable_params', 0))
            total = value.get('total', value.get('total_params', 0))
        elif isinstance(value, (tuple, list)) and len(value) == 2:
            trainable, total = value
        else:
            raise TypeError(
                "extra parameter hook must return (trainable, total) or a mapping"
            )
        if not isinstance(trainable, int) or not isinstance(total, int):
            raise TypeError("extra parameter counts must be integers")
        if trainable < 0 or total < 0 or trainable > total:
            raise ValueError("extra parameter counts must satisfy 0 <= trainable <= total")
        return trainable, total

    def _current_parameter_counts(self):
        counts = {}
        for client_id in self.visible_client_ids:
            trainable, total = self._parameter_counts(self._models[client_id])
            extra_trainable, extra_total = self._extra_parameter_counts(client_id)
            counts[client_id] = (
                trainable + extra_trainable,
                total + extra_total,
            )
        return counts

    def refresh_parameter_counts(self):
        """Recount model and optional extra client-owned parameters."""
        counts = self._current_parameter_counts()
        for client_id, (trainable, total) in counts.items():
            stats = self._client_stats[client_id]
            stats['trainable_params'] = trainable
            stats['total_params'] = total

    @staticmethod
    def payload_nbytes(payload):
        """Return logical bytes represented by a nested payload."""
        if payload is None:
            return 0
        if isinstance(payload, torch.Tensor):
            return payload.numel() * payload.element_size()
        if isinstance(payload, Mapping):
            return sum(
                CLIPEfficiencyTracker.payload_nbytes(value)
                for value in payload.values()
            )
        if isinstance(payload, (tuple, list, set)):
            return sum(
                CLIPEfficiencyTracker.payload_nbytes(value)
                for value in payload
            )
        if isinstance(payload, int) and not isinstance(payload, bool):
            if payload < 0:
                raise ValueError("payload byte counts must be non-negative")
            return payload
        raise TypeError(
            "payloads must contain tensors or non-negative integer byte counts"
        )

    def _algorithm_name(self):
        configured = getattr(getattr(self.algorithm, 'args', None), 'alg', '')
        name = configured or self.algorithm.__class__.__name__
        return str(name).lower().replace('-', '').replace('_', '')

    def _fedselect_payload(self, client_id):
        masks = getattr(self.algorithm, 'client_masks_for_agg', None)
        if masks is None:
            masks = getattr(self.algorithm, 'client_masks', None)
        if masks is None or client_id >= len(masks):
            return None

        parameters = dict(self._models[client_id].named_parameters())
        value_bytes = 0
        metadata_bytes = 0
        for name, mask in masks[client_id].items():
            parameter = parameters.get(name)
            if parameter is None:
                continue
            shared_values = int((mask == 0).sum().item())
            value_bytes += shared_values * parameter.element_size()
            metadata_bytes += mask.numel() * mask.element_size()
        return {
            'upload': {
                'shared_values': value_bytes,
                'mask_metadata': metadata_bytes,
            },
            # The client already owns its mask, so the response needs values only.
            'download': {'shared_values': value_bytes},
        }

    def _known_payload(self, client_id):
        name = self._algorithm_name()
        model = self._models[client_id]

        if name.startswith('fedsalora'):
            shared = [
                parameter for parameter_name, parameter in model.named_parameters()
                if 'lora_A' in parameter_name
            ]
            return {'upload': shared, 'download': shared}
        if name.startswith('fedotp') and hasattr(model, 'ctx'):
            shared = model.ctx[0]
            return {'upload': shared, 'download': shared}
        if name.startswith('fedpgp') and hasattr(model, 'sigma'):
            return {'upload': model.sigma, 'download': model.sigma}
        if name.startswith('fedselect'):
            return self._fedselect_payload(client_id)
        return None

    def communication_payload(self, client_id):
        """Return this client's logical upload and download payloads."""
        self._require_visible(client_id)
        hook = self._communication_hook
        if hook is not None:
            payload = hook(self.algorithm, client_id)
        else:
            hook = getattr(self.algorithm, 'clip_efficiency_payload', None)
            payload = hook(client_id) if hook is not None else None
        if payload is None:
            payload = self._known_payload(client_id)
        if payload is None:
            model = self._models[client_id]
            parameters = dict(model.named_parameters())
            default = [
                parameters[name] for name in shared_parameter_names(model)
            ]
            payload = {'upload': default, 'download': default}

        if isinstance(payload, Mapping):
            if 'upload' not in payload or 'download' not in payload:
                raise ValueError("payload mapping must contain upload and download")
            return payload['upload'], payload['download']
        if isinstance(payload, (tuple, list)) and len(payload) == 2:
            return payload[0], payload[1]
        raise TypeError("payload hook must return (upload, download) or a mapping")

    def communication_bytes(self, client_id):
        """Return ``(upload_bytes, download_bytes)`` for one client round."""
        upload, download = self.communication_payload(client_id)
        return self.payload_nbytes(upload), self.payload_nbytes(download)

    def complete_round(self):
        """Account for one successfully completed communication round."""
        clients = {}
        for client_id in self.visible_client_ids:
            upload, download = self.communication_bytes(client_id)
            clients[client_id] = {
                'upload_bytes': upload,
                'download_bytes': download,
            }
        round_upload = sum(item['upload_bytes'] for item in clients.values())
        round_download = sum(item['download_bytes'] for item in clients.values())

        for client_id, item in clients.items():
            stats = self._client_stats[client_id]
            stats['upload_bytes'] += item['upload_bytes']
            stats['download_bytes'] += item['download_bytes']
            stats['last_round_upload_bytes'] = item['upload_bytes']
            stats['last_round_download_bytes'] = item['download_bytes']
        self.completed_rounds += 1
        return {
            'round': self.completed_rounds,
            'upload_bytes': round_upload,
            'download_bytes': round_download,
            'clients': clients,
        }

    record_completed_round = complete_round

    def record_evaluation(self):
        """Collect once per evaluation event; reuse for its validation and tests."""
        prepare = getattr(self.algorithm, 'prepare_global_evaluation', None)
        if prepare is not None:
            prepare(self.visible_client_ids)
        hook = getattr(self.algorithm, 'clip_evaluation_payload', None)
        if hook is None:
            return
        for client_id in self.visible_client_ids:
            payload = hook(client_id)
            upload = self.payload_nbytes(payload['upload'])
            download = self.payload_nbytes(payload['download'])
            stats = self._client_stats[client_id]
            stats['upload_bytes'] += upload
            stats['download_bytes'] += download
            stats['evaluation_upload_bytes'] += upload
            stats['evaluation_download_bytes'] += download

    def _require_visible(self, client_id):
        if client_id not in self._client_stats:
            raise ValueError(f"client {client_id} is not a visible client")

    def _cuda_device(self, client_id, device=None):
        if device is not None:
            resolved = torch.device(device)
        else:
            model = self._models[client_id]
            tensor = next(model.parameters(), None)
            if tensor is None:
                tensor = next(model.buffers(), None)
            resolved = tensor.device if tensor is not None else torch.device('cpu')
        if resolved.type != 'cuda' or not torch.cuda.is_available():
            return None
        if resolved.index is None:
            resolved = torch.device('cuda', torch.cuda.current_device())
        return resolved

    @staticmethod
    def _nested_tensors(value):
        if isinstance(value, torch.Tensor):
            yield value
        elif isinstance(value, torch.nn.Module):
            for parameter in value.parameters():
                yield parameter
                if parameter.grad is not None:
                    yield parameter.grad
            yield from value.buffers()
        elif isinstance(value, Mapping):
            for item in value.values():
                yield from CLIPEfficiencyTracker._nested_tensors(item)
        elif isinstance(value, (tuple, list, set)):
            for item in value:
                yield from CLIPEfficiencyTracker._nested_tensors(item)

    @staticmethod
    def _unique_storage_bytes(values, device):
        storages = {}
        for value in values:
            for tensor in CLIPEfficiencyTracker._nested_tensors(value):
                if tensor.device != device:
                    continue
                storage = tensor.untyped_storage()
                key = (tensor.device, storage.data_ptr())
                storages[key] = storage.nbytes()
        return sum(storages.values())

    def _client_deployment_bytes(self, client_id, device):
        owned = [self._models[client_id]]
        optimizers = getattr(self.algorithm, 'optimizers', None)
        if optimizers is not None and client_id < len(optimizers):
            optimizer = optimizers[client_id]
            if optimizer is not None:
                owned.append(optimizer.state)
        hook = getattr(
            self.algorithm, 'clip_efficiency_memory_payload', None)
        if hook is not None:
            extra = hook(client_id)
            if extra is not None:
                owned.append(extra)
        return self._unique_storage_bytes(owned, device)

    def begin_client(self, client_id, device=None):
        """Reset CUDA peak stats and isolate unrelated resident allocations."""
        self._require_visible(client_id)
        device = self._cuda_device(client_id, device)
        if device is not None:
            torch.cuda.synchronize(device)
            allocated = int(torch.cuda.memory_allocated(device))
            deployment = self._client_deployment_bytes(client_id, device)
            self._unrelated_cuda_bytes[client_id] = max(
                0, allocated - deployment)
            torch.cuda.reset_peak_memory_stats(device)

    def end_client(self, client_id, device=None):
        """Capture the current client's deployable CUDA-memory peak."""
        self._require_visible(client_id)
        device = self._cuda_device(client_id, device)
        peak = 0
        if device is not None:
            torch.cuda.synchronize(device)
            process_peak = int(torch.cuda.max_memory_allocated(device))
            unrelated = self._unrelated_cuda_bytes.pop(client_id, 0)
            peak = max(0, process_peak - unrelated)
        stats = self._client_stats[client_id]
        stats['peak_cuda_bytes'] = max(stats['peak_cuda_bytes'], peak)
        self.overall_peak_cuda_bytes = max(self.overall_peak_cuda_bytes, peak)
        return peak

    @contextmanager
    def track_client_cuda(self, client_id, device=None):
        """Context manager around one client's sequential training work."""
        self.begin_client(client_id, device)
        try:
            yield
        finally:
            self.end_client(client_id, device)

    def record_cuda_peak(self, peak_bytes, client_id=None):
        """Record an externally measured peak, useful for custom execution."""
        if not isinstance(peak_bytes, int) or peak_bytes < 0:
            raise ValueError("peak_bytes must be a non-negative integer")
        if client_id is not None:
            self._require_visible(client_id)
            stats = self._client_stats[client_id]
            stats['peak_cuda_bytes'] = max(stats['peak_cuda_bytes'], peak_bytes)
        self.overall_peak_cuda_bytes = max(
            self.overall_peak_cuda_bytes, peak_bytes)

    def state_dict(self):
        """Return serializable tracker state for checkpointing."""
        return {
            'version': self._STATE_VERSION,
            'visible_client_ids': list(self.visible_client_ids),
            'completed_rounds': self.completed_rounds,
            'overall_peak_cuda_bytes': self.overall_peak_cuda_bytes,
            'clients': deepcopy(self._client_stats),
        }

    def validate_state_dict(self, state):
        """Validate saved counters without mutating this tracker."""
        if not isinstance(state, Mapping):
            raise TypeError("efficiency tracker state must be a mapping")
        if state.get('version') != self._STATE_VERSION:
            raise ValueError("unsupported efficiency tracker state version")
        visible = tuple(int(i) for i in state.get('visible_client_ids', ()))
        if visible != self.visible_client_ids:
            raise ValueError("tracker state visible clients do not match this fold")

        completed_rounds = state.get('completed_rounds')
        overall_peak = state.get('overall_peak_cuda_bytes')
        clients = state.get('clients', {})
        if not isinstance(completed_rounds, int) or completed_rounds < 0:
            raise ValueError("completed_rounds must be a non-negative integer")
        if not isinstance(overall_peak, int) or overall_peak < 0:
            raise ValueError("overall_peak_cuda_bytes must be non-negative")
        if not isinstance(clients, Mapping):
            raise TypeError("client tracker states must be a mapping")

        normalized_clients = {int(key): value for key, value in clients.items()}
        if set(normalized_clients) != set(self.visible_client_ids):
            raise ValueError("tracker state client counters do not match this fold")
        counter_names = (
            'upload_bytes', 'download_bytes',
            'evaluation_upload_bytes', 'evaluation_download_bytes',
            'last_round_upload_bytes', 'last_round_download_bytes',
            'peak_cuda_bytes',
        )
        validated_counters = {}
        for client_id, saved in normalized_clients.items():
            if not isinstance(saved, Mapping):
                raise TypeError("client tracker state must be a mapping")
            validated_counters[client_id] = {}
            for key in counter_names:
                value = saved.get(key)
                if not isinstance(value, int) or value < 0:
                    raise ValueError(f"client {client_id} {key} must be non-negative")
                validated_counters[client_id][key] = value
        return completed_rounds, overall_peak, validated_counters

    def load_state_dict(self, state):
        """Restore counters while rejecting state from a different client fold."""
        completed_rounds, overall_peak, validated_counters = (
            self.validate_state_dict(state))
        parameter_counts = self._current_parameter_counts()

        for client_id, counters in validated_counters.items():
            self._client_stats[client_id].update(counters)
            trainable, total = parameter_counts[client_id]
            self._client_stats[client_id]['trainable_params'] = trainable
            self._client_stats[client_id]['total_params'] = total
        self.completed_rounds = completed_rounds
        self.overall_peak_cuda_bytes = max(
            overall_peak,
            max(counters['peak_cuda_bytes']
                for counters in validated_counters.values()),
        )

    def snapshot(self):
        """Return per-client metrics and one-client deployment averages."""
        self.refresh_parameter_counts()
        clients = deepcopy(self._client_stats)
        client_count = len(clients)
        total_trainable = sum(
            stats['trainable_params'] for stats in clients.values())
        total_params = sum(
            stats['total_params'] for stats in clients.values())
        references = {
            getattr(self._models[cid], 'full_biomedclip_params', None)
            for cid in self.visible_client_ids
        }
        if len(references) != 1:
            raise ValueError('all clients must use the same full BiomedCLIP reference')
        reference = references.pop()
        if reference is None:
            if str(getattr(getattr(self.algorithm, 'args', None),
                           'model', '')).startswith('biomedclip'):
                raise ValueError('missing full dual-tower BiomedCLIP parameter count')
            reference = (total_params + client_count // 2) // client_count
        overall = {
            'reference_total_params': int(reference),
            # Deployment cost describes one client architecture. For a
            # heterogeneous fold, report the nearest-integer macro average and
            # retain both exact per-client values and fleet totals separately.
            'deployed_trainable_params': (
                total_trainable + client_count // 2) // client_count,
            'deployed_total_params': (
                total_params + client_count // 2) // client_count,
            'total_across_visible_trainable_params': total_trainable,
            'total_across_visible_total_params': total_params,
            'cumulative_upload_bytes': sum(
                stats['upload_bytes'] for stats in clients.values()
            ),
            'cumulative_download_bytes': sum(
                stats['download_bytes'] for stats in clients.values()
            ),
            'evaluation_upload_bytes': sum(
                stats['evaluation_upload_bytes'] for stats in clients.values()),
            'evaluation_download_bytes': sum(
                stats['evaluation_download_bytes'] for stats in clients.values()),
            'peak_cuda_bytes': max(
                self.overall_peak_cuda_bytes,
                max(stats['peak_cuda_bytes'] for stats in clients.values()),
            ),
        }
        return {
            'visible_client_ids': list(self.visible_client_ids),
            'completed_rounds': self.completed_rounds,
            'clients': clients,
            'overall': overall,
        }
