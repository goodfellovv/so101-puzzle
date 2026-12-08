"""Collect clockwise quarter turns with the cube already between the jaws."""

from act_pipeline.collect_held_skill import YAW_SKILL, main


if __name__ == "__main__":
    main(default_skill=YAW_SKILL)
