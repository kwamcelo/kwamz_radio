import { useFocusEffect, useRouter } from "expo-router";
import { useCallback, useState } from "react";

import { MyRadiosScreen } from "../screens/MyRadiosScreen";

export default function MyRadiosRoute() {
  const router = useRouter();
  const [refreshKey, setRefreshKey] = useState(0);
  // Coming back from a radio may mean "Keep going" made a new one.
  useFocusEffect(useCallback(() => setRefreshKey((k) => k + 1), []));
  return (
    <MyRadiosScreen
      refreshKey={refreshKey}
      onBack={() => router.back()}
      onOpenRadio={(id) => router.push({ pathname: "/radio/[id]", params: { id } })}
    />
  );
}
