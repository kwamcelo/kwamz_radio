// Credit for MusicBrainz genre tags (the label filter). The derived dump is CC BY-NC-SA
// 4.0: name MusicBrainz and link the licence wherever radios use it.
import { Linking, StyleSheet, Text } from "react-native";

export const MUSICBRAINZ_CREDIT = "Genre data from MusicBrainz (CC BY-NC-SA)";
export const MUSICBRAINZ_URL = "https://musicbrainz.org";
export const LICENCE_URL = "https://creativecommons.org/licenses/by-nc-sa/4.0/";

// A radio filtered by labels says so in its model_version ("...+labels", or "+labels-dc"
// when artists MusicBrainz hasn't tagged fell back to Discogs styles).
export const usesLabels = (modelVersion: string) =>
  modelVersion.split("+").some((step) => step === "labels" || step.startsWith("labels-"));

export function MusicBrainzCredit({ testID = "credit" }: { testID?: string }) {
  return (
    <Text testID={testID} style={styles.credit}>
      Genre data from{" "}
      <Text
        testID={`${testID}-musicbrainz`}
        accessibilityRole="link"
        style={styles.link}
        onPress={() => Linking.openURL(MUSICBRAINZ_URL)}
      >
        MusicBrainz
      </Text>{" "}
      (
      <Text
        testID={`${testID}-licence`}
        accessibilityRole="link"
        style={styles.link}
        onPress={() => Linking.openURL(LICENCE_URL)}
      >
        CC BY-NC-SA
      </Text>
      )
    </Text>
  );
}

const styles = StyleSheet.create({
  credit: { color: "#666", fontSize: 12, paddingHorizontal: 16, paddingVertical: 24 },
  link: { textDecorationLine: "underline" },
});
