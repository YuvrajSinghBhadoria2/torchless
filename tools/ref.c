// Reference harness: talks to libllama directly so we can compare
// token ids, raw logits and greedy token streams against our numpy/triton
// implementation. Not part of the engine; ground truth only.
//
// usage:
//   ref tokenize <model> <add_special 0|1> <text>
//   ref dump     <model> <out.bin> <id> [id ...]
//   ref gen      <model> <n> <text>
#include <llama.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static struct llama_model * load(const char * path) {
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    struct llama_model * m = llama_model_load_from_file(path, mp);
    if (!m) { fprintf(stderr, "load failed: %s\n", path); exit(1); }
    return m;
}

static struct llama_context * ctx_for(struct llama_model * m, int n_ctx) {
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = n_ctx;
    cp.embeddings = true;
    struct llama_context * c = llama_init_from_model(m, cp);
    if (!c) { fprintf(stderr, "ctx failed\n"); exit(1); }
    return c;
}

int main(int argc, char ** argv) {
    if (argc < 3) { fprintf(stderr, "usage: ref tokenize|dump|gen ...\n"); return 2; }
    const char * mode = argv[1];
    const char * path = argv[2];

    if (strcmp(mode, "tokenize") == 0) {
        int add_special = atoi(argv[3]);
        const char * text = argv[4];
        struct llama_model * m = load(path);
        const struct llama_vocab * v = llama_model_get_vocab(m);
        int cap = (int)strlen(text) * 4 + 64;
        int32_t * ids = malloc(sizeof(int32_t) * cap);
        int n = llama_tokenize(v, text, (int32_t)strlen(text), ids, cap, add_special, true);
        if (n < 0) { fprintf(stderr, "tokenize needs %d\n", -n); return 1; }
        for (int i = 0; i < n; i++) printf("%d%c", ids[i], i + 1 == n ? '\n' : ' ');
        fprintf(stderr, "n_tokens=%d\n", n);
        return 0;
    }

    if (strcmp(mode, "dump") == 0) {
        const char * out = argv[3];
        int n = argc - 4;
        llama_token * ids = malloc(sizeof(llama_token) * n);
        for (int i = 0; i < n; i++) ids[i] = atoi(argv[4 + i]);
        struct llama_model * m = load(path);
        // A small n_ctx and an absolute output index make llama.cpp return
        // stale logits for some architectures; use a roomy ctx + last output.
        struct llama_context * c = ctx_for(m, n + 256);
        struct llama_batch b = llama_batch_get_one(ids, n);
        if (llama_decode(c, b) != 0) { fprintf(stderr, "decode failed\n"); return 1; }
        const float * logits = llama_get_logits_ith(c, -1);
        if (!logits) { fprintf(stderr, "null logits\n"); return 1; }
        int nv = llama_vocab_n_tokens(llama_model_get_vocab(m));
        FILE * f = fopen(out, "wb");
        fwrite(logits, sizeof(float), nv, f);
        fclose(f);
        fprintf(stderr, "wrote %d logits\n", nv);
        return 0;
    }

    if (strcmp(mode, "fin") == 0) {
        // dump final hidden state (input to output_norm / lm_head) for last token of context
        const char * out = argv[3];
        int n = argc - 4;
        llama_token * ids = malloc(sizeof(llama_token) * n);
        for (int i = 0; i < n; i++) ids[i] = atoi(argv[4 + i]);
        struct llama_model * m = load(path);
        struct llama_context * c = ctx_for(m, n + 8);
        struct llama_batch b = llama_batch_init(n, 0, 1);
        for (int i = 0; i < n; i++) {
            b.token[i] = ids[i];
            b.pos[i] = i;
            b.n_seq_id[i] = 1;
            b.seq_id[i][0] = 0;
            b.logits[i] = (i == n - 1);
        }
        b.n_tokens = n;
        if (llama_decode(c, b) != 0) { fprintf(stderr, "decode failed\n"); return 1; }
        const float * h = llama_get_embeddings_ith(c, n - 1);
        int n_embd = llama_model_n_embd(m);
        FILE * f = fopen(out, "wb");
        fwrite(h, sizeof(float), n_embd, f);
        fclose(f);
        fprintf(stderr, "wrote %d final hidden floats\n", n_embd);
        return 0;
    }

    if (strcmp(mode, "layer") == 0) {
        // usage: ref layer <model> <out.bin> <lid> <id> [id ...]
        const char * out = argv[3];
        int lid = atoi(argv[4]);
        int n = argc - 5;
        llama_token * ids = malloc(sizeof(llama_token) * n);
        for (int i = 0; i < n; i++) ids[i] = atoi(argv[5 + i]);
        struct llama_model * m = load(path);
        struct llama_context * c = ctx_for(m, n + 8);
        llama_set_embeddings_layer_inp(c, (uint32_t) lid, true);
        struct llama_batch b = llama_batch_get_one(ids, n);
        b.logits[n - 1] = 1;
        if (llama_decode(c, b) != 0) { fprintf(stderr, "decode failed\n"); return 1; }
        const float * h = llama_get_embeddings_layer_inp(c, (uint32_t) lid);
        int n_embd = llama_model_n_embd(m);
        FILE * f = fopen(out, "wb");
        fwrite(h, sizeof(float), n_embd, f);
        fclose(f);
        fprintf(stderr, "wrote %d layer %d input floats\n", n_embd, lid);
        return 0;
    }

    if (strcmp(mode, "dumptext") == 0) {
        // usage: ref dumptext <model> <out.bin> <n_ctx> <text>
        const char * out = argv[3];
        int n_ctx = atoi(argv[4]);
        const char * text = argv[5];
        struct llama_model * m = load(path);
        const struct llama_vocab * v = llama_model_get_vocab(m);
        int cap = (int)strlen(text) * 4 + 64;
        int32_t * ids = malloc(sizeof(int32_t) * cap);
        int n = llama_tokenize(v, text, (int32_t)strlen(text), ids, cap, true, true);
        if (n < 0) { fprintf(stderr, "tokenize needs %d\n", -n); return 1; }
        fprintf(stderr, "ids:");
        for (int i = 0; i < n; i++) fprintf(stderr, " %d", ids[i]);
        fprintf(stderr, "\n");
        struct llama_context * c = ctx_for(m, n_ctx);
        if (llama_decode(c, llama_batch_get_one(ids, n)) != 0) { fprintf(stderr, "decode failed\n"); return 1; }
        const float * logits = llama_get_logits_ith(c, -1);
        if (!logits) { fprintf(stderr, "null logits\n"); return 1; }
        int nv = llama_vocab_n_tokens(v);
        FILE * f = fopen(out, "wb");
        fwrite(logits, sizeof(float), nv, f);
        fclose(f);
        fprintf(stderr, "wrote %d logits\n", nv);
        return 0;
    }

    if (strcmp(mode, "gen") == 0) {
        int want = atoi(argv[3]);
        const char * text = argv[4];
        struct llama_model * m = load(path);
        const struct llama_vocab * v = llama_model_get_vocab(m);
        struct llama_context * c = ctx_for(m, (int)strlen(text) * 4 + want + 64);
        int cap = (int)strlen(text) * 4 + 64;
        int32_t * ids = malloc(sizeof(int32_t) * cap);
        int n = llama_tokenize(v, text, (int32_t)strlen(text), ids, cap, true, true);
        if (n < 0) { fprintf(stderr, "tokenize needs %d\n", -n); return 1; }
        if (llama_decode(c, llama_batch_get_one(ids, n)) != 0) { fprintf(stderr, "decode failed\n"); return 1; }
        for (int i = 0; i < want; i++) {
            const float * logits = llama_get_logits_ith(c, -1);
            int nv = llama_vocab_n_tokens(v);
            int best = 0;
            for (int t = 1; t < nv; t++) if (logits[t] > logits[best]) best = t;
            printf("%d%c", best, i + 1 == want ? '\n' : ' ');
            fflush(stdout);
            llama_token tok = best;
            if (llama_decode(c, llama_batch_get_one(&tok, 1)) != 0) { fprintf(stderr, "decode failed at %d\n", i); return 1; }
        }
        return 0;
    }

    fprintf(stderr, "unknown mode %s\n", mode);
    return 2;
}
