// Read one image-first message in a new conversation. Use a private working
// directory for runtime caches. The host owns prompts and scoring limits.
#include "conversation.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void check(LiteRtLmStatusCode status, const char *call) {
  if (status != kLiteRtLmStatusOk) {
    fprintf(stderr, "%s failed (%d): %s\n", call, status, litert_lm_get_last_error_message());
    exit(1);
  }
}
#define CHECK(call) check(call, #call)

int main(int argc, char **argv) {
  if (argc != 5 || (strcmp(argv[2], "cpu") && strcmp(argv[2], "gpu"))) {
    fputs("Usage: page MODEL cpu|gpu MESSAGE.json MAX_TOKENS\n", stderr);
    return 2;
  }
  char *end;
  long limit = strtol(argv[4], &end, 10);
  if (*end || limit < 1 || limit > INT_MAX) return 2;
  FILE *file = fopen(argv[3], "rb");
  if (!file) { perror(argv[3]); return 1; }
  char message[8192];
  size_t n = fread(message, 1, sizeof(message) - 1, file);
  if (ferror(file) || !feof(file)) { fputs("Invalid message file\n", stderr); return 1; }
  message[n] = '\0';
  fclose(file);
  LiteRtLmEngineSettings *settings;
  LiteRtLmEngine *engine;
  LiteRtLmSamplerParams *sampler;
  LiteRtLmSessionConfig *session;
  LiteRtLmConversationConfig *config;
  LiteRtLmConversation *conversation;
  LiteRtLmJsonResponse *response;
  const char *json;
  CHECK(litert_lm_engine_settings_create(argv[1], argv[2], "cpu", NULL, &settings));
  CHECK(litert_lm_engine_settings_set_cache_dir(settings, "."));
  CHECK(litert_lm_engine_settings_enable_benchmark(settings));
  CHECK(litert_lm_engine_settings_set_num_threads(settings, 4));
  CHECK(litert_lm_engine_create(settings, &engine));
  CHECK(litert_lm_sampler_params_create(kLiteRtLmSamplerTypeTopP, &sampler));
  CHECK(litert_lm_sampler_params_set_top_k(sampler, 1));
  CHECK(litert_lm_sampler_params_set_top_p(sampler, 1.0f));
  CHECK(litert_lm_sampler_params_set_temperature(sampler, 0.0f));
  CHECK(litert_lm_session_config_create(&session));
  CHECK(litert_lm_session_config_set_sampler_params(session, sampler));
  CHECK(litert_lm_session_config_set_max_output_tokens(session, (int)limit));
  CHECK(litert_lm_conversation_config_create(&config));
  CHECK(litert_lm_conversation_config_set_session_config(config, session));
  CHECK(litert_lm_conversation_create(engine, config, &conversation));
  CHECK(litert_lm_conversation_send_message(conversation, message, NULL, NULL, &response));
  CHECK(litert_lm_json_response_get_string(response, &json));
  LiteRtLmBenchmarkInfo *info;
  size_t prefill_turns, decode_turns, prefill_tokens, decode_tokens;
  double prefill_rate, decode_rate;
  int context = 0;
  CHECK(litert_lm_conversation_get_benchmark_info(conversation, &info));
  CHECK(litert_lm_benchmark_info_get_max_num_tokens(info, &context));
  CHECK(litert_lm_benchmark_info_get_num_prefill_turns(info, &prefill_turns));
  CHECK(litert_lm_benchmark_info_get_num_decode_turns(info, &decode_turns));
  if (!prefill_turns || !decode_turns) {
    fputs("Missing generation counters\n", stderr);
    return 1;
  }
  CHECK(litert_lm_benchmark_info_get_prefill_token_count_at(info, prefill_turns-1, &prefill_tokens));
  CHECK(litert_lm_benchmark_info_get_decode_token_count_at(info, decode_turns-1, &decode_tokens));
  CHECK(litert_lm_benchmark_info_get_prefill_tokens_per_sec_at(info, prefill_turns-1, &prefill_rate));
  CHECK(litert_lm_benchmark_info_get_decode_tokens_per_sec_at(info, decode_turns-1, &decode_rate));
  printf("{\"response\":%s,\"prefill_count\":%zu,\"decode_count\":%zu,"
         "\"version\":\"" LITERT_LM_RELEASE "\",\"context\":%d,"
         "\"prefill_tps\":%.8g,\"decode_tps\":%.8g}\n",
         json, prefill_tokens, decode_tokens, context, prefill_rate, decode_rate);
  litert_lm_benchmark_info_delete(info);
  litert_lm_json_response_delete(response);
  litert_lm_conversation_delete(conversation);
  litert_lm_conversation_config_delete(config);
  litert_lm_session_config_delete(session);
  litert_lm_sampler_params_delete(sampler);
  litert_lm_engine_delete(engine);
  litert_lm_engine_settings_delete(settings);
  return 0;
}
