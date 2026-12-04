import { createContext, useContext, useEffect, useMemo, useState, type ReactNode } from "react";

import type { Song } from "../api/client";
import type { Player, PlayerStatus } from "./types";

const PlayerContext = createContext<Player | null>(null);

type NowPlaying = {
  status: PlayerStatus;
  songId: string | null;
  /** The loaded queue, in play order. */
  queue: readonly Song[];
};
const NowPlayingContext = createContext<NowPlaying>({ status: "idle", songId: null, queue: [] });

/** Provides the player, and what it's playing (followed from the app's start, so it's
 * known on every screen). */
export function PlayerProvider({ player, children }: { player: Player; children: ReactNode }) {
  const { status, songId } = usePlayerState(player);
  const [queue, setQueue] = useState(() => player.queued());
  useEffect(
    () =>
      player.subscribe((event) => {
        if (event.type === "queue") setQueue(player.queued());
      }),
    [player],
  );
  const nowPlaying = useMemo(() => ({ status, songId, queue }), [status, songId, queue]);
  return (
    <PlayerContext.Provider value={player}>
      <NowPlayingContext.Provider value={nowPlaying}>{children}</NowPlayingContext.Provider>
    </PlayerContext.Provider>
  );
}

export function usePlayer(): Player {
  const player = useContext(PlayerContext);
  if (!player) throw new Error("usePlayer needs a <PlayerProvider>");
  return player;
}

/** The player's status, current song and queue, as known since the app started. */
export function useNowPlaying(): NowPlaying {
  return useContext(NowPlayingContext);
}

/** The player's status and current song, kept up to date from its events. */
export function usePlayerState(player: Player): { status: PlayerStatus; songId: string | null } {
  const [status, setStatus] = useState<PlayerStatus>("idle");
  const [songId, setSongId] = useState<string | null>(null);
  useEffect(
    () =>
      player.subscribe((event) => {
        if (event.type === "status") setStatus(event.status);
        else if (event.type === "track") setSongId(event.songId);
      }),
    [player],
  );
  return { status, songId };
}
