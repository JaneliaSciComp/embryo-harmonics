import argparse
import logging
import os
import time

from embryoharmonics.celegans import OvoidModel, save_axisymmetric_harmonics, save_ovoid
from embryoharmonics.celegans.ovoid_horn import CAP_TREATMENTS, compute_horn_z_harmonics


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate the meridian mesh and the Webster-Horn (in z) "
        "approximate harmonics of the ovoid (pre-twitch) embryo geometry. There is one geometry for all "
        "time points, stored under time point 0."
    )
    parser.add_argument("path", help="Path to the csv file of outline Fourier coefficients")
    parser.add_argument(
        "--output-file",
        default=os.path.join(os.getcwd(), "results", "ovoid_horn_z_harmonics.h5"),
        help="HDF5 file to write the meridian mesh and harmonics to; a sibling "
        ".xdmf file is generated alongside it (default: %(default)s)",
    )
    parser.add_argument(
        "--n-harmonics",
        type=int,
        default=300,
        help="Number of harmonics to compute (default: %(default)s)",
    )
    parser.add_argument(
        "--mesh-size",
        type=float,
        default=5,
        help="Mesh size used to generate the meridian mesh (default: %(default)s)",
    )
    parser.add_argument(
        "--radial-extension",
        type=float,
        default=0.5,
        metavar="UM",
        help="Push the outline out by this many microns before meshing, so "
        "that all cells fit (default: %(default)s)",
    )
    parser.add_argument(
        "--flip",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Point the first tip of the outline (theta = 0) to the negative "
        "instead of the positive AP direction (default: %(default)s)",
    )
    parser.add_argument(
        "--caps",
        choices=CAP_TREATMENTS,
        default="natural",
        help="Treatment of the round caps: solve on the whole axis (natural), "
        "cut them flat at a maximal wall angle (flat), or keep the wall-slope "
        "terms (corrected) (default: %(default)s)",
    )
    parser.add_argument(
        "--max-wall-angle",
        type=float,
        default=60.0,
        metavar="DEGREES",
        help="Wall angle against the axis at which flat caps cut the body "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--max-orders",
        type=int,
        nargs=3,
        default=None,
        metavar=("AXIAL", "RADIAL", "ANGULAR"),
        help="Instead of the --n-harmonics lowest modes, compute all modes up "
        "to these (0-based, inclusive) axial, radial and angular orders, e.g. "
        "10 4 4. With the cos/sin pair of every angular order above 0, these "
        "are (AXIAL + 1) * (RADIAL + 1) * (2 * ANGULAR + 1) harmonics, sorted "
        "by angular, radial and axial order instead of by eigenvalue",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Set up logging
    log_dir = os.path.join(os.getcwd(), "logs")
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger("embryoharmonics")
    logger.setLevel(logging.INFO)
    timestr = time.strftime("%Y%m%d-%H%M%S")
    handler = logging.FileHandler(os.path.join(log_dir, f"process_geometry_{timestr}.log"))
    formatter = logging.Formatter("[%(asctime)s - %(name)s] %(levelname)s: %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)

    ovoid = OvoidModel.from_csv(
        args.path,
        radial_extension=args.radial_extension,
        flip=args.flip,
    )
    output_file = os.path.normpath(args.output_file)
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    mesh = ovoid.generate_meridian_mesh(mesh_size=args.mesh_size)
    harmonics, labels = compute_horn_z_harmonics(
        mesh, ovoid, n=args.n_harmonics, caps=args.caps,
        max_orders=args.max_orders, max_wall_angle=args.max_wall_angle,
    )

    logger.info("Saving meridian mesh and harmonics to %s", output_file)
    save_axisymmetric_harmonics(output_file, 0, harmonics, labels)
    save_ovoid(output_file, ovoid)


if __name__ == "__main__":
    main()
