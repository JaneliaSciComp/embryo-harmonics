import argparse
import logging
import os
import time

from tqdm import tqdm

from embryoharmonics import celegans
from embryoharmonics.celegans import (
    compute_webster_horn_meridian_harmonics,
    save_axisymmetric_harmonics,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate meridian meshes and Webster-Horn approximate "
        "harmonics for all (rotationally symmetrized) C. elegans embryo model "
        "time steps."
    )
    parser.add_argument("path", help="Path to celegans_models.h5")
    parser.add_argument(
        "--output-file",
        default=os.path.join(os.getcwd(), "results", "horn_embryo_harmonics.h5"),
        help="HDF5 file to write meridian meshes and harmonics to; a sibling "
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
        default=0.0,
        metavar="UM",
        help="Push the outline out by this many microns before meshing, e.g. "
        "half a cell diameter since the model is fitted to nucleus positions "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--taper",
        type=float,
        default=0.0,
        metavar="FRACTION",
        help="Continue the tail along its end tangents until the radius has "
        "dropped by this fraction, e.g. 0.8 (default: %(default)s, no continuation)",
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
    handler = logging.FileHandler(
        os.path.join(log_dir, f"process_all_geometries_{timestr}.log")
    )
    formatter = logging.Formatter("[%(asctime)s - %(name)s] %(levelname)s: %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)

    # Load the embryo model and process each time step
    embryo_model_loader = celegans.EmbryoModelLoader(args.path)
    output_file = os.path.normpath(args.output_file)
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    for time_step in tqdm(embryo_model_loader.time_steps):
        logger.info("Processing time step %d", time_step)
        embryo_model = embryo_model_loader.load(time_step, symmetric=True)
        if args.radial_extension or args.taper:
            embryo_model = celegans.expand_and_extend_tail(
                embryo_model,
                radial_offset=args.radial_extension / celegans.gene_data.VOXEL_SIZE_UM,
                linear_fraction=args.taper,
            )
        mesh = embryo_model.generate_meridian_mesh(mesh_size=args.mesh_size)
        harmonics, labels = compute_webster_horn_meridian_harmonics(
            mesh, embryo_model, n=args.n_harmonics, max_orders=args.max_orders
        )

        logger.info("Saving meridian mesh and harmonics to %s", output_file)
        save_axisymmetric_harmonics(output_file, time_step, harmonics, labels)


if __name__ == "__main__":
    main()
