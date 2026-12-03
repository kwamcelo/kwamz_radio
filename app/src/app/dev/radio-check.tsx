import { useRouter } from "expo-router";

import { RadioCheckScreen } from "../../screens/RadioCheckScreen";

export default function RadioCheckRoute() {
  const router = useRouter();
  return <RadioCheckScreen onBack={() => router.back()} />;
}
