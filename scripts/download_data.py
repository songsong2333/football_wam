#!/usr/bin/env python3
"""
Download and prepare soccer data.

This script downloads data from SoccerNet or StatsBomb and prepares
it for training.
"""

import argparse
import logging
from pathlib import Path

from src.data import SoccerNetDownloader, StatsBombLoader
from src.data.preprocessor import create_training_samples

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Download soccer data")
    parser.add_argument("--dataset", type=str, default="soccer_net",
                       choices=["soccer_net", "statsbomb", "synthetic"],
                       help="Dataset to download")
    parser.add_argument("--split", type=str, default="train",
                       choices=["train", "val", "test", "all"],
                       help="Dataset split to download")
    parser.add_argument("--num-matches", type=int, default=100,
                       help="Number of matches to download")
    parser.add_argument("--data-dir", type=str, default="data/raw",
                       help="Directory to store raw data")
    parser.add_argument("--output-dir", type=str, default="data/processed",
                       help="Directory to store processed data")
    parser.add_argument("--cache-dir", type=str, default="data/cache",
                       help="Cache directory")
    parser.add_argument("--validate", action="store_true",
                       help="Validate downloaded data")

    args = parser.parse_args()

    logger.info(f"Downloading {args.dataset} data ({args.split} split)")

    if args.dataset == "soccer_net":
        downloader = SoccerNetDownloader(args.data_dir)

        if args.split == "all":
            splits = ["train", "val", "test"]
        else:
            splits = [args.split]

        matches = []
        for split in splits:
            split_matches = downloader.download_all(split, args.num_matches // len(splits))
            matches.extend(split_matches)

        logger.info(f"Downloaded {len(matches)} matches")

    elif args.dataset == "statsbomb":
        loader = StatsBombLoader(args.data_dir)

        # For demo, use synthetic match IDs
        match_ids = [f"match_{i}" for i in range(args.num_matches)]

        matches = []
        for match_id in match_ids:
            match = loader.load_match(match_id)
            if match is not None:
                matches.append(match)

        logger.info(f"Loaded {len(matches)} matches")

    elif args.dataset == "synthetic":
        from src.data.soccer_net_downloader import SoccerNetLoader

        loader = SoccerNetLoader(args.data_dir)
        matches = []

        for i in range(args.num_matches):
            match = loader._generate_synthetic_match(f"synthetic_{i}")
            matches.append(match)

        logger.info(f"Generated {len(matches)} synthetic matches")

    # Validate if requested
    if args.validate and matches:
        logger.info("Validating matches...")
        for match in matches[:5]:  # Validate first 5
            if not match.states:
                logger.warning(f"Match {match.match_id} has no states")
            if len(match.states) < 100:
                logger.warning(f"Match {match.match_id} has fewer than 100 frames")

        logger.info("Validation complete")

    # Create training samples
    if args.split == "train" or args.split == "all":
        logger.info("Creating training samples...")

        output_path = Path(args.output_dir) / "training_data.npy"
        create_training_samples(matches, args.cache_dir, str(output_path))

        logger.info(f"Training samples saved to {output_path}")

    logger.info("Done!")


if __name__ == "__main__":
    main()