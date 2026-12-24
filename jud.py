import argparse

import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image


def load_and_preprocess_image(image_path: str, image_size: int = 256) -> torch.Tensor:
    image = Image.open(image_path).convert("RGB")
    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ]
    )
    return transform(image)


def gram_matrix(input_tensor: torch.Tensor) -> torch.Tensor:
    if input_tensor.dim() == 3:
        input_tensor = input_tensor.unsqueeze(0)

    a, b, c, d = input_tensor.size()
    features = input_tensor.view(a * b, c * d)
    gram = torch.mm(features, features.t())
    return gram.div(a * b * c * d)


def compute_image_quality_metrics(
    content_image: torch.Tensor,
    style_image: torch.Tensor,
    generated_image: torch.Tensor,
) -> tuple[float, float]:
    content_image = torch.clamp(content_image, 0, 1)
    style_image = torch.clamp(style_image, 0, 1)
    generated_image = torch.clamp(generated_image, 0, 1)

    content_gray = transforms.functional.rgb_to_grayscale(content_image)
    generated_gray = transforms.functional.rgb_to_grayscale(generated_image)

    sobel_kernel_x = torch.tensor(
        [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32
    ).view(1, 1, 3, 3)
    sobel_kernel_y = torch.tensor(
        [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32
    ).view(1, 1, 3, 3)

    sobel_x_content = F.conv2d(content_gray.unsqueeze(0), sobel_kernel_x, padding=1)
    sobel_y_content = F.conv2d(content_gray.unsqueeze(0), sobel_kernel_y, padding=1)
    sobel_magnitude_content = torch.sqrt(sobel_x_content**2 + sobel_y_content**2)

    sobel_x_generated = F.conv2d(generated_gray.unsqueeze(0), sobel_kernel_x, padding=1)
    sobel_y_generated = F.conv2d(generated_gray.unsqueeze(0), sobel_kernel_y, padding=1)
    sobel_magnitude_generated = torch.sqrt(sobel_x_generated**2 + sobel_y_generated**2)

    sobel_loss = F.l1_loss(sobel_magnitude_generated, sobel_magnitude_content).item()
    gram_loss = F.l1_loss(gram_matrix(generated_image), gram_matrix(style_image)).item()
    return sobel_loss, gram_loss


def evaluate_thresholds(
    sobel_loss: float,
    gram_loss: float,
    sobel_threshold: float | None,
    gram_threshold: float | None,
) -> bool | None:
    checks = []
    if sobel_threshold is not None:
        checks.append(sobel_loss <= sobel_threshold)
    if gram_threshold is not None:
        checks.append(gram_loss <= gram_threshold)
    if not checks:
        return None
    return all(checks)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Heuristic quality check for CoCoDiff outputs.")
    parser.add_argument("--content", required=True, help="Path to the content image.")
    parser.add_argument("--style", required=True, help="Path to the style image.")
    parser.add_argument("--generated", required=True, help="Path to the generated image.")
    parser.add_argument("--image_size", type=int, default=256, help="Resize images before evaluation.")
    parser.add_argument(
        "--sobel-threshold",
        dest="sobel_threshold",
        type=float,
        default=None,
        help="Optional upper bound for Sobel loss.",
    )
    parser.add_argument(
        "--gram-threshold",
        dest="gram_threshold",
        type=float,
        default=None,
        help="Optional upper bound for Gram loss.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()

    with torch.no_grad():
        content_img = load_and_preprocess_image(args.content, args.image_size)
        style_img = load_and_preprocess_image(args.style, args.image_size)
        generated_img = load_and_preprocess_image(args.generated, args.image_size)
        sobel_loss, gram_loss = compute_image_quality_metrics(content_img, style_img, generated_img)

    print(f"Sobel Loss: {sobel_loss:.6f}")
    print(f"Gram Loss: {gram_loss:.6f}")

    passed = evaluate_thresholds(sobel_loss, gram_loss, args.sobel_threshold, args.gram_threshold)
    if passed is None:
        print("No thresholds provided. Reported metrics only.")
        return

    if passed:
        print("Result: PASS")
        raise SystemExit(0)

    print("Result: FAIL")
    raise SystemExit(1)


if __name__ == "__main__":
    main()
