import { Modal, Pressable, StyleSheet, Text, View } from "react-native";

type Props = {
  visible: boolean;
  title: string;
  body: string;
  onOk: () => void;
  testID?: string;
};

/** A small pop-up that only needs acknowledging: a title, a message and an OK button. */
export function Notice({ visible, title, body, onOk, testID }: Props) {
  return (
    <Modal visible={visible} transparent animationType="fade" onRequestClose={onOk}>
      <View style={styles.backdrop}>
        <View style={styles.card} testID={testID} accessibilityViewIsModal>
          <Text style={styles.title} accessibilityRole="header">
            {title}
          </Text>
          <Text style={styles.body}>{body}</Text>
          <Pressable
            testID={testID && `${testID}-ok`}
            accessibilityRole="button"
            onPress={onOk}
            style={({ pressed }) => [styles.ok, pressed && styles.pressed]}
          >
            <Text style={styles.okText}>OK</Text>
          </Pressable>
        </View>
      </View>
    </Modal>
  );
}

const styles = StyleSheet.create({
  backdrop: {
    flex: 1,
    alignItems: "center",
    justifyContent: "center",
    padding: 32,
    backgroundColor: "rgba(0,0,0,0.4)",
  },
  card: { width: "100%", borderRadius: 14, padding: 20, gap: 12, backgroundColor: "#fff" },
  title: { fontSize: 18, fontWeight: "700" },
  body: { fontSize: 15, lineHeight: 21, color: "#333" },
  ok: {
    alignSelf: "flex-end",
    paddingVertical: 8,
    paddingHorizontal: 24,
    borderRadius: 18,
    backgroundColor: "#5b2bd6",
  },
  okText: { color: "#fff", fontSize: 16, fontWeight: "600" },
  pressed: { opacity: 0.6 },
});
