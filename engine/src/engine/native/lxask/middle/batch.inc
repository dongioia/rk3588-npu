// SPDX-License-Identifier: AGPL-3.0-only
// Branch the already resident common prefix into four independent sequences.
auto group = [&](FILE *oracle, char backend) {
    constexpr int ids[] = {0, 1, 3, 4};
    vector<Token> inputs[4];
    int pos[4]{}, row[4]{};
    llama_sampler *sam[4]{};
    string text[4];
    auto batch = llama_batch_init(512, 0, 1);
    auto add = [&](int i, Token id, bool last) {
        int j = batch.n_tokens++;
        require(j < 512, "batch overflow");
        batch.token[j] = id;
        batch.pos[j] = pos[i]++;
        batch.n_seq_id[j] = 1;
        batch.seq_id[j][0] = i;
        batch.logits[j] = last;
        if (last)
            row[i] = j;
    };
    auto start = Clock::now();
    int common = cache.size();
    for (int i = 0; i < 4; i++) {
        string p = "<|im_start|>system\n" + system +
                   "<|im_end|>\n<|im_start|>user\nQuestion: " + questions[ids[i]] +
                   "<|im_end|>\n<|im_start|>assistant\n";
        inputs[i].resize(512);
        int n = llama_tokenize(vocab, p.data(), p.size(), inputs[i].data(), 512, true, true);
        require(n > 0 && n <= 512, "prompt length");
        inputs[i].resize(n);
        common = min(common, n - 1);
        for (int k = 0; k < common; k++)
            if (inputs[i][k] != cache[k]) {
                common = k;
                break;
            }
        sam[i] = llama_sampler_chain_init(llama_sampler_chain_default_params());
        llama_sampler_chain_add(sam[i], llama_sampler_init_penalties(V, 64, 1.1f, 0, 0));
        llama_sampler_chain_add(sam[i], llama_sampler_init_greedy());
    }
    auto mem = llama_get_memory(ctx);
    require(common > 0 && llama_memory_seq_rm(mem, 0, common, -1), "prefix branch");
    for (int i = 0; i < 4; i++) {
        if (i)
            llama_memory_seq_cp(mem, 0, i, 0, common);
        pos[i] = common;
        for (int j = common; j < int(inputs[i].size()); j++)
            add(i, inputs[i][j], j + 1 == int(inputs[i].size()));
    }
    int count = 0, steps = 0, tiles = 0;
    double first = 0, finish[4]{};
    while (batch.n_tokens) {
        if (batch.n_tokens >= 4)
            tiles += 3;
        require(!llama_decode(ctx, batch), "grouped decode");
        batch.n_tokens = 0;
        for (int i = 0; i < 4; i++)
            if (!finish[i]) {
                require(count < int(frames.size()), "group length");
                auto &f = frames[count++];
                auto logits = llama_get_logits_ith(ctx, row[i]);
                require(logits, "group logits");
                memcpy(f.logits, logits, sizeof f.logits);
                f.id = llama_sampler_sample(sam[i], ctx, row[i]);
                if (llama_vocab_is_eog(vocab, f.id))
                    finish[i] = ms(start);
                else {
                    char buf[1024];
                    int n = llama_token_to_piece(vocab, f.id, buf, sizeof buf, 0, false);
                    require(n >= 0, "piece");
                    text[i].append(buf, n);
                    add(i, f.id, true);
                }
            }
        if (!steps++)
            first = ms(start);
    }
    double elapsed = ms(start);
    for (int i = 0; i < 4; i++)
        llama_sampler_free(sam[i]);
    llama_batch_free(batch);
    for (int j = 0; j < count; j++) {
        Frame ref;
        for (float a : frames[j].logits)
            require(isfinite(a), "nonfinite group");
        if (write)
            require(fwrite(&frames[j], sizeof ref, 1, oracle) == 1, "write group");
        else
            require(fread(&ref, sizeof ref, 1, oracle) == 1 &&
                        !memcmp(&ref, &frames[j], sizeof ref),
                    "group oracle");
    }
    if (write)
        for (auto &s : text) {
            replace(s.begin(), s.end(), '\n', ' ');
            cout << "reply " << s << endl;
        }
    if (active)
        require(active->calls == tiles, "batch dispatch count");
    cout << "group " << backend << " " << count << " " << tiles << " " << first << " " << elapsed;
    for (double dt : finish)
        cout << " " << dt;
    cout << endl;
};
