"""Check the DihedralConv1D model and its SR Jacobian on a Slurm compute node."""

import argparse
import os

from ed_fidelity import print_json, require_compute_node
from ed_protocol import model_cost


def check_ring(length, device):
    import torch

    from ed_fit import build_model, one_hot
    from vmc_utils_gpu import compute_log_psi_jacobian_vmap

    width, nmax = 5, 6
    occupations = torch.tensor([
        [2, 0, 1, 3, 0, 0, 1, 1, 0, 1, 1, 2, 1, 0, 1, 2],
        [1, 2, 1, 0, 2, 1, 0, 1, 2, 0, 0, 2, 1, 1, 1, 1],
    ], device=device)
    inputs = one_hot(occupations[:, :length], nmax + 1)
    model = build_model("DihedralConv1D", length, nmax, width).to(device).eval()
    parameters = tuple(model.parameters())
    count, forward_flops = model_cost("DihedralConv1D", length, nmax, width)
    assert count == sum(param.numel() for param in parameters)
    convolutions = (model.lift, model.group_conv, model.group_conv_d4)
    assert [layer.dilation[0] for layer in convolutions] == [1, 2, 4]
    convolution_weights = sum(layer.weight.numel() for layer in convolutions)
    assert forward_flops == 4 * length * convolution_weights + 2 * length * width + 2 * model.readout.weight.numel()

    def gradients(configurations):
        configurations = configurations.detach().requires_grad_()
        return torch.autograd.grad(model(configurations).sum(), (configurations, *parameters))

    def error(actual, expected):
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
        return (actual - expected).abs().max().item()

    with torch.no_grad():
        features, logits = model.site_features(inputs), model(inputs)
    assert features.shape == (len(inputs), 2, width, length)
    assert logits.shape == (len(inputs),)
    assert (features[:, 0] - features[:, 1]).abs().max().item() > 1e-5
    assert (features - features.roll(1, dims=-1)).abs().max().item() > 1e-5
    feature_error = scalar_error = gradient_error = 0.0
    input_gradient, *parameter_gradients = gradients(inputs)
    for layer in convolutions[1:]:
        group_gradient = next(grad for param, grad in zip(parameters, parameter_gradients) if param is layer.weight)
        assert group_gradient[:, :width].abs().max().item() > 1e-5
        assert group_gradient[:, width:].abs().max().item() > 1e-5

    sites = torch.arange(length, device=device)
    for reflected in (False, True):
        for shift in range(length):
            source = (sites - shift) % length
            if reflected:
                source = length - 1 - source
            transformed = inputs.index_select(1, source)
            expected_features = features.index_select(-1, source)
            if reflected:
                expected_features = expected_features.flip(1)
            with torch.no_grad():
                feature_error = max(feature_error, error(model.site_features(transformed), expected_features))
                scalar_error = max(scalar_error, error(model(transformed), logits))
            actual_input, *actual_parameters = gradients(transformed)
            gradient_error = max(gradient_error, error(actual_input, input_gradient.index_select(1, source)))
            for actual, expected in zip(actual_parameters, parameter_gradients):
                gradient_error = max(gradient_error, error(actual, expected))

    direct = torch.stack([
        torch.cat([grad.flatten() for grad in torch.autograd.grad(model(item[None]).sum(), parameters)])
        for item in inputs
    ])
    jacobian_error = error(compute_log_psi_jacobian_vmap(model, inputs), direct)
    return {
        "length": length, "group_elements_checked": 2 * length, "parameters": count,
        "forward_flops_per_config": forward_flops, "feature_max_abs_error": feature_error,
        "scalar_max_abs_error": scalar_error, "gradient_max_abs_error": gradient_error,
        "sr_jacobian_max_abs_error": jacobian_error,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    require_compute_node()
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    from ed_fit import configure_runtime

    device = configure_runtime(dict(device=args.device, threads=1, seed=123))
    print_json({"status": "pass", "device": args.device, "rings": [check_ring(n, device) for n in (7, 8, 16)]})


if __name__ == "__main__":
    main()
