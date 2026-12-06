"""The baseline radio with every seed treated as unknown, without the owner's playlists:
same release, same artist, similar artists, shared tags, Apple genres. Shows how good a
radio from a stand-in is."""

from kwamz_api.generators.methods import baseline, forced_stand_in
from kwamz_api.generators.seeds import STAND_IN_FINDERS, personal

FINDERS = tuple(f for f in STAND_IN_FINDERS if f is not personal.playlist_stand_in)

METHOD = forced_stand_in(
    "stand_in", "baseline, seed forced through the stand-in", baseline.build, FINDERS
)
