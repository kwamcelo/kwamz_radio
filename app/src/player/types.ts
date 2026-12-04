// The playback seam. MusicKitPlayer implements it now; D1 adds a YouTube player.
import type { Song } from "../api/client";

export type PlaybackProvider = "apple" | "youtube";

/** "idle": nothing loaded yet. */
export type PlayerStatus = "idle" | "playing" | "paused" | "stopped";

export type PlayerEvent =
  | { type: "status"; status: PlayerStatus }
  /** The song now at the head of the queue (null when the queue is empty or ended). */
  | { type: "track"; songId: string | null }
  /** The loaded queue changed (see `queued()`). */
  | { type: "queue" };

export interface Player {
  readonly provider: PlaybackProvider;
  /**
   * Replaces the queue with `songs`, starting at `startIndex`. Resolves to the songs
   * that can actually play on this provider, in order; the rest are skipped.
   * May ask the user for permission (e.g. Apple Music) the first time.
   */
  load(songs: Song[], startIndex: number): Promise<Song[]>;
  /** Adds `songs` to the end of the loaded queue without interrupting playback. Resolves
   * to the songs that can play, like `load`. */
  append(songs: Song[]): Promise<Song[]>;
  play(): Promise<void>;
  pause(): Promise<void>;
  seek(positionMs: number): Promise<void>;
  next(): Promise<void>;
  positionMs(): number;
  /** The loaded queue, in play order (what `load` and `append` accepted). */
  queued(): readonly Song[];
  /**
   * Adds the song to the user's own library on this provider, if the provider has one
   * (Apple Music does; YouTube doesn't). Can't be undone from the app.
   */
  addToLibrary?(song: Song): Promise<void>;
  /** Returns an unsubscribe function. */
  subscribe(listener: (event: PlayerEvent) => void): () => void;
}

/** The provider can't play at all here (no permission, no subscription, no native code). */
export class PlayerUnavailable extends Error {}
