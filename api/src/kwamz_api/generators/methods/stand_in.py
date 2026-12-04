"""The baseline radio with every seed treated as unknown: same artist, similar artists,
shared tags, Apple genres. Shows how good a radio from a stand-in is."""

from kwamz_api.generators.methods import baseline, forced_stand_in

METHOD = forced_stand_in("stand_in", "baseline, seed forced through the stand-in", baseline.build)
