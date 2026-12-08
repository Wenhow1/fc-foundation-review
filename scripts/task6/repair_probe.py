"""Fixed, training-only decoder probe and the e2/e3 repair acceptance rule."""

import hashlib
import math


ZERO_VALIDATION_MSE = 0.09756161
PROBE_EDGES = 512


class FixedTrainingProbe:
    """Keep the input and edge sample on CPU. Never expose individual targets."""

    def __init__(self, data):
        import torch

        candidates = [person for person in data.train if person.startswith('ABIDE-I/')
                      and 'AAL116' in data.rows[person]['atlases']]
        if not candidates:
            raise ValueError('Training roster contains no ABIDE-I/AAL116 probe candidate')
        person = min(candidates, key=lambda key: hashlib.sha256(
            ('task6-repair-probe-v1/' + key).encode()).digest())
        if person in data.validation:
            raise ValueError('Probe training participant also appears in validation')
        view = next(row for row in data.views(person) if row[0] == 'AAL116')
        # Both training arms get the identical e2, side-0 training augmentation.
        self.view, pairs, targets = data.example(person, view, 2, 0, 'full')
        generator = torch.Generator(device='cpu').manual_seed(233)
        indices = torch.randperm(len(targets), generator=generator)[:PROBE_EDGES]
        self.pairs = pairs[:, indices].contiguous()
        self.targets = targets[indices].contiguous()
        if len(indices) < 2 or not torch.isfinite(self.targets).all() or self.targets.std() == 0:
            raise ValueError('Fixed training probe needs at least two finite, distinct targets')
        digest = hashlib.sha256()
        _, profile, graph = self.view
        for tensor in (profile, graph.x, graph.edge_index, graph.edge_attr, self.pairs, self.targets):
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        self.fingerprint = digest.hexdigest()

    def measure(self, model):
        import torch
        from torch import nn

        decoder = model.decoder
        final_linear, output = decoder[-2:]
        if not isinstance(final_linear, nn.Linear) or not isinstance(output, (nn.Tanh, nn.Identity)):
            raise ValueError('Expected an edge decoder ending in Linear then Tanh or Identity')
        device = final_linear.weight.device
        gpu_indices = [device.index] if device.type == 'cuda' else []
        modes = [(module, module.training) for module in model.modules()]
        try:
            with torch.random.fork_rng(devices=gpu_indices), torch.inference_mode(False):
                model.eval()
                with torch.no_grad():
                    hidden = model.encode([self.view])[0].detach()
                # Probe dL/dH at the GPS output, avoiding an entire encoder backward pass.
                with torch.enable_grad():
                    hidden.requires_grad_(True)
                    pairs = self.pairs.to(device)
                    truth = self.targets.to(device)
                    left, right = hidden[pairs[0]], hidden[pairs[1]]
                    features = torch.cat((left + right, (left - right).abs(), left * right), 1)
                    raw = features
                    for layer in list(decoder.children())[:-1]:
                        raw = layer(raw)
                    raw = raw.flatten()
                    prediction = output(raw)
                    loss = torch.nn.functional.mse_loss(prediction, truth)
                    parameters = tuple(final_linear.parameters())
                    gradients = torch.autograd.grad(loss, (*parameters, hidden))
                with torch.no_grad():
                    # Only the small probe vectors and scalar norms leave the GPU.
                    p, y = prediction.double(), truth.double()
                    pc, yc = p - p.mean(), y - y.mean()
                    denom = torch.linalg.vector_norm(pc) * torch.linalg.vector_norm(yc)
                    corr = (pc * yc).sum() / denom if denom > 0 else None
                    grad_norm = torch.linalg.vector_norm(torch.stack([
                        torch.linalg.vector_norm(g.double()) for g in gradients[:-1]]))
                    metrics = dict(mse=loss, prediction_sd=p.std(unbiased=False), target_sd=y.std(unbiased=False),
                                   prediction_min=p.min(), prediction_max=p.max(), prediction_mean=p.mean(),
                                   preactivation_min=raw.min(), preactivation_max=raw.max(),
                                   preactivation_sd=raw.double().std(unbiased=False),
                                   outside_fraction=(p.abs() > 1).double().mean(),
                                   decoder_grad_norm=grad_norm,
                                   hidden_grad_norm=torch.linalg.vector_norm(gradients[-1].double()))
                    if isinstance(output, nn.Tanh):
                        metrics['saturation_fraction'] = (p.abs() == 1).double().mean()
                        metrics['near_saturation_fraction'] = (p.abs() >= 1 - 1e-6).double().mean()
                    values = {key: float(value) for key, value in metrics.items()}
                    finite = all(math.isfinite(v) for v in values.values())
                    if corr is not None:
                        values['correlation'] = float(corr)
                        finite = finite and math.isfinite(values['correlation'])
                    record = {key: v if math.isfinite(v) else None for key, v in values.items()}
                    record.setdefault('correlation', None)
                    record.setdefault('saturation_fraction', None)
                    record.setdefault('near_saturation_fraction', None)
                    return dict(record, output='tanh' if isinstance(output, nn.Tanh) else 'linear',
                                edges=len(self.targets), graph_sha256=self.fingerprint, finite=finite)
        finally:
            # Restoring each flag also preserves deliberately mixed train/eval submodules.
            for module, mode in modes:
                module.training = mode


def classify_repair(epoch_records, *, failure=None):
    """Classify completed epoch probes; one uncertain correlation is not numerical failure.

    The caller labels an interrupted process 'infrastructure' (OOM, I/O) or
    'numerical' (confirmed nonfinite loss/gradient). Missing epochs are pending.
    """
    def decision(status, reason):
        return {'status': status, 'reason': reason}

    if failure == 'infrastructure':
        return decision('infrastructure_failure', 'run or measurement interrupted')
    if failure == 'numerical':
        return decision('divergence', 'confirmed nonfinite training loss or gradient')
    if failure is not None:
        raise ValueError('failure must be None, infrastructure or numerical')
    rows = {r['epoch']: r for r in epoch_records if r.get('epoch') in (2, 3)}
    for epoch in (2, 3):
        if epoch not in rows:
            return decision('pending', f'awaiting epoch {epoch}')
    probes = []
    for epoch in (2, 3):
        row = rows[epoch]
        probe = row.get('probe')
        if row.get('validation_n') != 191 or row.get('val_recon') is None or not isinstance(probe, dict):
            return decision('infrastructure_failure', f'incomplete official epoch {epoch} evaluation')
        if ('finite' not in probe or not probe.get('graph_sha256') or probe.get('edges', 0) < 2
                or probe.get('output') not in ('tanh', 'linear')):
            return decision('infrastructure_failure', f'incomplete fixed probe for epoch {epoch}')
        if not probe['finite'] or not math.isfinite(row['val_recon']):
            return decision('divergence', f'nonfinite epoch {epoch} validation or probe')
        if any(probe.get(key) is None for key in ('prediction_sd', 'decoder_grad_norm', 'hidden_grad_norm')):
            return decision('infrastructure_failure', f'missing gradient or dispersion at epoch {epoch}')
        probes.append(probe)
    if any(probes[0][k] != probes[1][k] for k in ('graph_sha256', 'edges', 'output')):
        return decision('infrastructure_failure', 'epoch probes used different inputs or heads')
    if all(p['output'] == 'tanh' and p.get('saturation_fraction') == 1 and p['hidden_grad_norm'] == 0
           for p in probes):
        return decision('saturation', 'all sampled edges saturated with no hidden gradient at both epochs')
    if any(r['val_recon'] >= ZERO_VALIDATION_MSE for r in rows.values()):
        return decision('failed_mse', 'validation did not beat the zero predictor at both epochs')
    if any(p['prediction_sd'] <= 1e-6 or min(p['decoder_grad_norm'], p['hidden_grad_norm']) <= 0
           for p in probes):
        return decision('insufficient_signal', 'nonconstant predictions or active gradients not confirmed at both epochs')
    if any(p.get('correlation') is None or p['correlation'] <= 0 for p in probes):
        return decision('insufficient_signal', 'positive probe correlation not confirmed at both epochs')
    return decision('pass', 'e2 and e3 beat zero, with variable correlated predictions and active gradients')
