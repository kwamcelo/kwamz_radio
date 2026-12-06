"""AppleMusicClient.song_release against a fake Apple Music (never the network)."""

from typing import Any

import httpx
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

from kwamz_core.apple import API_BASE, AppleMusicClient, DeveloperTokenProvider

KEY_PEM = (
    ec.generate_private_key(ec.SECP256R1())
    .private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    .decode()
)


def track(i: int) -> dict[str, Any]:
    return {
        "id": f"t{i}",
        "type": "songs",
        "attributes": {"name": f"Song {i}", "artistName": "Odeal", "isrc": f"QZ{i:010d}"},
    }


def client(handler: Any) -> tuple[AppleMusicClient, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    http = httpx.Client(base_url=API_BASE, transport=httpx.MockTransport(record))
    return AppleMusicClient(DeveloperTokenProvider("T", "K", KEY_PEM), "ca", http), seen


def test_a_songs_release_comes_with_every_track_page() -> None:
    # Apple pages by less than asked here: its `next` says where to go on.
    def handler(request: httpx.Request) -> httpx.Response:
        path, offset = request.url.path, int(request.url.params.get("offset", 0))
        if path == "/v1/catalog/ca/songs/s1":
            album = {
                "id": "a1",
                "type": "albums",
                "attributes": {"name": "Away - EP", "artistName": "Odeal"},
            }
            return httpx.Response(
                200, json={"data": [{"id": "s1", "relationships": {"albums": {"data": [album]}}}]}
            )
        assert path == "/v1/catalog/ca/albums/a1/tracks"
        page = [track(i) for i in range(offset, min(offset + 100, 130))]
        if offset == 0:
            page.append({"id": "v1", "type": "music-videos", "attributes": {}})
        body: dict[str, Any] = {"data": page}
        if offset + 100 < 130:
            body["next"] = "/v1/catalog/ca/albums/a1/tracks?offset=100"
        return httpx.Response(200, json=body)

    apple, seen = client(handler)

    release = apple.song_release("s1")

    assert release is not None
    assert (release.album_id, release.name, release.artist) == ("a1", "Away - EP", "Odeal")
    assert not release.compilation
    assert [t.apple_id for t in release.tracks] == [f"t{i}" for i in range(130)]
    assert seen[0].url.params["include"] == "albums"
    assert [r.url.params.get("offset") for r in seen[1:]] == [None, "100"]
    assert len(seen) == 3


def test_a_song_without_an_album_has_no_release() -> None:
    apple, _ = client(lambda _r: httpx.Response(200, json={"data": [{"id": "s1"}]}))
    assert apple.song_release("s1") is None
