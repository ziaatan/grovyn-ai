GROVYN AI - PREPARED LEAF IMAGE DATASET

Purpose: initial 3-class leaf appearance classification experiment.
This is NOT a validated whole-seedling health or survival dataset.

Classes (normalized folder names):
- Healthy_Leaves: source folder Healthy Leaves
- Insect_Hole_Leaves: source folder Insect Hole Leaves
- Yellow_Leaves: source folder Yelow Leaf choila rm (source folder spelling preserved in original_path metadata)

Split: stratified 70% train / 15% validation / 15% test, random_state=42.
The validation and test splits are provisional. Confirm there are no related/near-duplicate specimens across splits if source provenance becomes available.

Important limitations:
- Images show individual leaves with plain backgrounds in inspected samples, not whole seedlings in field conditions.
- Labels describe the dataset visual categories; do not reinterpret them as a definitive plant-health diagnosis.
- Insect holes and yellowing do not alone prove decline or mortality of the entire seedling.
- No longitudinal identity linking the same seedling across dates is provided in this dataset.
- Use this dataset only for an initial leaf-image classification experiment and document the domain limitation.

Source archive: MA-LeafFruitDx processed dataset supplied by the project team.
Dataset landing page: https://data.mendeley.com/datasets/jpgggxz6xc/1
Check the source record and follow its attribution/license requirements in the final report.

Image files were not modified. The source zip had 2,307 readable JPEG images at 1024x1024; no corrupt files or exact-byte duplicate files were detected.
This prepared archive includes only the 1,410 images from the three leaf categories.