import com.google.ai.edge.litertlm.*;
import com.google.gson.*;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.Collections;
import java.util.Locale;

/** Single-turn CPU smoke test. Checks JSON without executing any calls. */
public final class NeedleCheck {
  public static void main(String[] args) throws Exception {
    if (args.length != 2) throw new IllegalArgumentException("Expected MODEL.litertlm cases.json");
    JsonArray cases;
    try (Reader in = new InputStreamReader(new FileInputStream(args[1]), StandardCharsets.UTF_8)) {
      cases = JsonParser.parseReader(in).getAsJsonArray();
    }
    EngineConfig config = new EngineConfig(args[0], new Backend.CPU(3, null),
        null, null, 256, null, ":nocache");
    SessionConfig greedy = new SessionConfig(new SamplerConfig(1, 1, 0, 42), null, false);
    int passed = 0;
    try (Engine engine = new Engine(config)) {
      engine.initialize();
      for (JsonElement entry : cases) {
        JsonObject row = entry.getAsJsonObject();
        String prompt = row.get("prompt").getAsString();
        try (Session session = engine.createSession(greedy)) {
          long start = System.nanoTime();
          session.runPrefill(Collections.singletonList(new InputData.Text(prompt)));
          long prefilled = System.nanoTime();
          String response = session.runDecode();
          long end = System.nanoTime();
          String open = "<tool_call>", close = "</tool_call>";
          int left = response.indexOf(open), right = response.indexOf(close);
          boolean ok = false;
          if (left >= 0 && left == response.lastIndexOf(open) && right > left
              && response.endsWith(close + "<|im_end|>")) {
            try {
              JsonElement calls = JsonParser.parseString(response.substring(left + open.length(), right));
              ok = calls.equals(row.get("expected"));
            } catch (JsonParseException ignored) {}
          }
          System.out.printf(Locale.ROOT, "%s  prefill %.1f ms  decode %.1f ms  %s%n",
              ok ? "PASS" : "FAIL", (prefilled-start)/1e6, (end-prefilled)/1e6,
              ok ? row.get("expected") : response);
          if (ok) passed++;
        }
      }
    }
    System.out.println(passed + "/" + cases.size() + " tool calls matched");
    if (passed != 8 || cases.size() != 8) System.exit(1);
  }
}
