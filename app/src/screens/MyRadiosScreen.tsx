import { useEffect, useState } from "react";
import { ActivityIndicator, FlatList, Pressable, StyleSheet, Text, View } from "react-native";

import type { Radio } from "../api/client";
import { describeError, useApi } from "../api/context";
import { Screen } from "../components/Screen";

type Props = {
  onOpenRadio: (radioId: string) => void;
  onBack?: () => void;
  /** Changes whenever the screen comes back into view, to pick up radios made meanwhile. */
  refreshKey?: number;
};

/** Every radio the user has made, newest first. Opening one replays it exactly as saved. */
export function MyRadiosScreen({ onOpenRadio, onBack, refreshKey = 0 }: Props) {
  const api = useApi();
  const [radios, setRadios] = useState<Radio[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    api
      .GET("/radios")
      .then(({ data, response }) => {
        if (cancelled) return;
        if (data) {
          setRadios(data);
          setError(null);
        } else setError(describeError(response.status, "Couldn't load your radios."));
      })
      .catch(() => !cancelled && setError(describeError(undefined, "")));
    return () => {
      cancelled = true;
    };
  }, [api, refreshKey]);

  const back = onBack && { label: "‹ Back", onPress: onBack, testID: "back" };
  return (
    <Screen title="My radios" left={back}>
      {error && (
        <Text style={styles.error} accessibilityRole="alert">
          {error}
        </Text>
      )}
      {!radios && !error && <ActivityIndicator testID="loading" style={styles.spinner} />}
      {radios?.length === 0 && (
        <Text style={styles.empty}>No radios yet. Search for a song to start one.</Text>
      )}
      <FlatList
        data={radios ?? []}
        keyExtractor={(r) => r.id}
        renderItem={({ item }) => (
          <Pressable
            testID={`radio-${item.id}`}
            accessibilityRole="button"
            onPress={() => onOpenRadio(item.id)}
            style={({ pressed }) => [styles.row, pressed && styles.pressed]}
          >
            <Text style={styles.title} numberOfLines={1}>
              Radio from {item.seed_song.title}
            </Text>
            <View style={styles.meta}>
              <Text style={styles.subtitle} numberOfLines={1}>
                {item.seed_song.artist} · {formatDate(item.created_at)}
                {item.parent_radio_id ? " · continued" : ""}
              </Text>
            </View>
          </Pressable>
        )}
      />
    </Screen>
  );
}

function formatDate(iso: string): string {
  return new Date(iso).toLocaleDateString(undefined, {
    month: "short",
    day: "numeric",
    hour: "numeric",
    minute: "2-digit",
  });
}

const styles = StyleSheet.create({
  row: { paddingVertical: 12, paddingHorizontal: 16, gap: 2 },
  pressed: { opacity: 0.6 },
  title: { fontSize: 16, fontWeight: "500" },
  meta: { flexDirection: "row" },
  subtitle: { fontSize: 14, color: "#666" },
  spinner: { marginVertical: 16 },
  error: { color: "#c0392b", marginHorizontal: 16, marginBottom: 8 },
  empty: { color: "#666", marginHorizontal: 16 },
});
