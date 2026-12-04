import nativeMusicKit, { type MusicKit as Native } from "../../modules/kwamz-musickit";
import type { Song } from "../api/client";
import { PlayerUnavailable, type Player, type PlayerEvent } from "./types";

/** Apple Music through the native KwamzMusicKit module. */
export class MusicKitPlayer implements Player {
  readonly provider = "apple" as const;
  /** apple_id -> song id, for the queue that is loaded now. */
  private songIds = new Map<string, string>();
  private queue: Song[] = [];
  private listeners = new Set<(event: PlayerEvent) => void>();

  constructor(private readonly native: Native | null = nativeMusicKit) {}

  private get kit(): Native {
    if (!this.native) throw new PlayerUnavailable("Apple Music playback needs the iOS app");
    return this.native;
  }

  /** Apple Music asks for permission on first playback, not at sign-up. */
  private async authorize(): Promise<void> {
    const kit = this.kit;
    let status = kit.authorizationStatus();
    if (status === "notDetermined") status = await kit.requestAuthorization();
    if (status !== "authorized") {
      throw new PlayerUnavailable("Allow kwamz radio to use Apple Music in Settings to play");
    }
    if (!(await kit.canPlayCatalogContent())) {
      throw new PlayerUnavailable("Playing needs an Apple Music subscription");
    }
  }

  async load(songs: Song[], startIndex: number): Promise<Song[]> {
    await this.authorize();
    const playable = songs.filter((s) => s.apple_id);
    const start = songs[startIndex]?.apple_id ?? null;
    const startAt = Math.max(
      0,
      playable.findIndex((s) => s.apple_id === start),
    );
    // Known before the queue is set: the player announces the new song while setQueue
    // is still running. Put back if setQueue fails (the old queue is still loaded).
    const before = { songIds: this.songIds, queue: this.queue };
    this.setLoaded(new Map(playable.map((s) => [s.apple_id as string, s.id])), playable);
    let queued: Set<string>;
    try {
      queued = new Set(
        await this.kit.setQueue(
          playable.map((s) => s.apple_id as string),
          startAt,
        ),
      );
    } catch (e) {
      this.setLoaded(before.songIds, before.queue);
      throw e;
    }
    const loaded = playable.filter((s) => queued.has(s.apple_id as string));
    this.setLoaded(new Map(loaded.map((s) => [s.apple_id as string, s.id])), loaded);
    return loaded;
  }

  async append(songs: Song[]): Promise<Song[]> {
    const playable = songs.filter((s) => s.apple_id);
    const queued = new Set(await this.kit.appendToQueue(playable.map((s) => s.apple_id as string)));
    const added = playable.filter((s) => queued.has(s.apple_id as string));
    for (const s of added) this.songIds.set(s.apple_id as string, s.id);
    this.queue = [...this.queue, ...added];
    this.emit({ type: "queue" });
    return added;
  }

  private setLoaded(songIds: Map<string, string>, queue: Song[]): void {
    this.songIds = songIds;
    this.queue = queue;
    this.emit({ type: "queue" });
  }

  private emit(event: PlayerEvent): void {
    this.listeners.forEach((l) => l(event));
  }

  queued = (): readonly Song[] => this.queue;

  play = () => this.kit.play();
  pause = () => this.kit.pause();
  seek = (positionMs: number) => this.kit.seek(positionMs);
  next = () => this.kit.skipToNext();
  positionMs = () => this.native?.getPositionMs() ?? 0;

  async addToLibrary(song: Song): Promise<void> {
    if (!song.apple_id) throw new PlayerUnavailable("This song isn't on Apple Music");
    await this.authorize();
    await this.kit.addToLibrary(song.apple_id);
  }

  subscribe(listener: (event: PlayerEvent) => void): () => void {
    this.listeners.add(listener);
    const kit = this.native;
    if (!kit) return () => this.listeners.delete(listener);
    const subs = [
      kit.addListener("onPlaybackStateChange", ({ status }) =>
        listener({ type: "status", status }),
      ),
      kit.addListener("onNowPlayingChange", ({ appleId }) =>
        listener({ type: "track", songId: appleId ? (this.songIds.get(appleId) ?? null) : null }),
      ),
    ];
    return () => {
      this.listeners.delete(listener);
      subs.forEach((s) => s.remove());
    };
  }
}
