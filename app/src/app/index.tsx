import { useRouter } from "expo-router";

import { useAuth } from "../auth/context";
import { SearchScreen } from "../screens/SearchScreen";

export default function SearchRoute() {
  const router = useRouter();
  const auth = useAuth();
  return (
    <SearchScreen
      onOpenRadio={(id) => router.push({ pathname: "/radio/[id]", params: { id } })}
      onMyRadios={() => router.push("/radios")}
      onSignOut={() => auth.signOut()}
      onRadioCheck={__DEV__ ? () => router.push("/dev/radio-check") : undefined}
    />
  );
}
