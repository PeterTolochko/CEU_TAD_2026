# Language models and word embeddings

The 60-slide deck follows sequence probabilities, bigram Markov chains, smoothing, evaluation, distributional meaning, Word2Vec, cosine similarity, document averages, and semantic axes. Visual examples include a transition graph and matrix, a generated path, context access in different model families, CBOW and skip-gram, the relation between embedding weights and hidden activations, and semantic projection. Research figures illustrate cultural associations and latent semantic scaling. Five "Questions?" slides separate the main themes and close the deck. The notebook practical is planned for the next class; notebook instructions are below.

The editable source is main.tex. It contains all tables and diagrams, with the three original paper figures embedded as compressed image data in the preamble. No external figures or course files are needed. Compile with pdfLaTeX in a standard LaTeX installation:

    latexmk -pdf main.tex

Alternatively, run pdflatex main.tex twice. The compiled deck is main.pdf.

The draft adapts CEU 2025 Meeting 10 and MethodsNET 2026 Day 4. Research citations appear on relevant slides. Short numerical examples and vectors are illustrative. Instructor notes explain the numerical examples and research figures.

Embedded research figures: Kozlowski, Taddy, and Evans (2019), Figures 2B and 5 (doi:10.1177/0003122419877135), and Watanabe (2021), Figure 7 (doi:10.1080/19312458.2020.1832976). Originals were reused from the MethodsNET course assets. LSS in the original Watanabe paper uses LSA/SVD; LSX is the package name. It is distinguished from the Word2Vec semantic-axis illustration.

## Interactive language-model demonstration

Open markov_language_model.jl in Pluto. From Julia, start Pluto with:

    using Pluto
    Pluto.run()

Then open the notebook file through Pluto's main menu. If Pluto is not installed, install it with Julia's package manager first. Pluto manages the notebook's PlutoUI dependency automatically. No external corpus, trained model, or plotting package is needed.

The demo includes an editable training corpus, unigram/bigram/trigram probabilities and raw counts, step-by-step generation with reset and resampling, smoothing, and a sentence-probability calculation. A separate subject-verb agreement example shows what changes when the retained context grows. Start with the default bigram model and alpha zero to reproduce the slide calculations. Generation is capped at 40 tokens. Changes to the corpus, model settings, prefix, or seed reset the walk; Reset replays the current sample and New sample changes the draw.

The full Markov graph shows states, transition probabilities, the current state, and the sampled path. A view selector switches to the current state's outgoing probabilities without resetting generation. Higher-order models use token histories as states; the unigram graph groups all non-end tokens on one self-loop. For graphs exceeding 18 states or 120 arrows, the demo falls back to the exact current-row view. The graph uses native SVG and needs no plotting package.

The training-corpus selector offers the editable toy text, all four bundled SOTU speeches, or an individual speech: George W. Bush (2008), Barack Obama (2010 and 2016), and Donald Trump (2020). These come from the repository's data/sotu_sample.csv and are embedded in the notebook, so the notebook still needs no external data file, CSV reader, or download. The prepared sample has 1,506 sentences and 25,171 word tokens under the notebook's tokenizer.

SOTU sentences were prepared offline with English Punkt, splitting within paragraphs and preserving speech boundaries. Bracketed stage directions were removed and whitespace normalized; some unbracketed speaker and audience labels remain. Original word order and stopwords are retained. Sentence segmentation is heuristic. Switching corpora resets generation and supplies an appropriate example sentence for scoring; changing model order or smoothing rescores the entered sentence.

Probability and count tables preview at most 12 contexts and 12 token types, always including the start context and end token. An Other tokens column aggregates omitted columns. The model retains the full vocabulary and all observed transitions; the preview does not renormalize probabilities. Start SOTU generation with zero smoothing, compare bigrams and trigrams, and use the current-row graph to inspect likely continuations.

## Interactive static embeddings

Open static_embeddings.jl in Pluto, using the same launch instructions above. This is another self-contained notebook: 5,000 real pretrained vectors and 120 SOTU paragraphs are embedded in the file. The only nonstandard runtime dependency is PlutoUI; no model download, Python installation, or GPU is needed.

Sections 1–6 cover embedding coordinates and cosine similarity, nearest neighbours, a fixed PCA word map, vector arithmetic, semantic axes, and paragraph averages. The map automatically includes the section 2 query and exactly the neighbours shown in its list, using the same neighbour-count slider. The query is orange and its neighbours are pink. The background-group selector controls additional reference words. The PCA basis and scales stay fixed as the displayed words change. Similarity searches and axis scores use the original 50-dimensional space and bundled 5,000-word vocabulary. Section 7 adds optional live training in a separate model.

The vectors are Stanford GloVe 6B 50d, trained on Wikipedia 2014 and Gigaword 5, obtained through the Gensim data mirror. The original 400,000-word model is described on the [Stanford GloVe page](https://nlp.stanford.edu/projects/glove/); vector data are released under [PDDL](https://opendatacommons.org/licenses/pddl/1.0/). The bundled subset includes available SOTU paragraph vocabulary, classroom terms, and common words in source-file order. Values are stored as little-endian Float32 with portable Base64 decoding, without fitting or altering their geometry. The source SHA-256 and selection details are in SE_VECTOR_SOURCE in the notebook. Original download SHA-256: 5c55f98957aa9fed8d2ac5fb1dcff57af3b23c5a3ee7af3f7945f8d49198eb24.

The SOTU material comes from data/sotu_sample.csv. For each speech, 30 paragraphs are selected at evenly spaced positions among those with at least 35 alphabetic tokens. Bracketed stage directions are removed and whitespace normalized. Original paragraph IDs and speech metadata are retained. This is a teaching sample, not a representative sample of presidents or years. The repository does not identify the original archive. Source CSV SHA-256: 67532571185a547ee9a710e7241a5d5fa9688dfeb01569133b2b3e3299bcf178.

Paragraph means retain repeated words and use raw pretrained vectors, then normalize the mean for cosine comparisons or axis scoring. A visible option removes a documented list of common function words. Coverage uses eligible tokens after that filter; paragraphs with no usable vector or insufficient coverage are excluded. The poor/rich and security/rights anchor presets are editable and update the word and paragraph rankings.

## Optional live Word2Vec training

Section 7 trains a genuine skip-gram model with negative sampling, implemented in Julia using standard libraries. It starts with random input vectors and zero output vectors and learns both with sequential binary-example SGD. Five independent noise draws per observed pair use the retained word frequencies raised to 0.75, sampled with replacement, including possible draws of the observed context. The objective follows [Mikolov et al. (2013)](https://arxiv.org/abs/1310.4546). The retained input vectors become the displayed embeddings; the pretrained GloVe model remains a separate space.

The training-corpus selector offers editable invented recipe sentences, all four full sample speeches (1,506 sentences; 25,171 tokens), 20 delivered speeches spanning 1980–2020 (5,968 sentences; 109,359 tokens), or the entire course SOTU corpus: all 240 records from 1790–2020, with 72,114 sentences and 1,970,133 tokens. The full corpus includes 138 written annual messages and 102 delivered speeches, without year/type/president filtering. The 20-speech sample is evenly selected among delivered speeches in meeting_slides/meeting_07/sotu.csv; its metadata are in SE_TRAINING_SOTU_META. Full-corpus provenance, per-record boundaries, and checksums are in SE_TRAINING_SOTU_FULL_META. English Punkt segmented each original paragraph separately during preparation. Runtime training uses the notebook's lowercase word tokenizer with internal apostrophes and keeps function words.

The full corpus is stored as a compressed Base64 payload and is decoded/decompressed only when a full-corpus training request is submitted. Zlib_jll is bundled with Julia and is already listed in the embedded manifest. No Python, NLP model, or training-data download is needed. The full corpus uses the same visible vocabulary and pair budgets as the smaller options; all records contribute to counts and candidate contexts before sampling. The report distinguishes the total available pairs from the fixed pair sample used in each epoch.

Controls for corpus, window, epochs, seed, minimum frequency, and pair budget remain browser-side drafts until Train Word2Vec is clicked. The training request captures their values. Display queries and cosine-matrix word lists update without retraining; changing draft settings keeps the previous run labelled with its submitted settings. Reset results clears the run. Native child input/change events are stopped so they cannot accidentally resubmit a previous training command.

The demonstration uses 20 dimensions, a fixed symmetric window over original token positions, no frequent-word subsampling, and at most 2,000 retained word types. Missing or infrequent tokens keep their original positions; pairs never cross sentence boundaries. A reservoir sample spreads a bounded pair budget across the corpus, and the same sample is shuffled and reused each epoch. The pair cap is per epoch; requests exceeding two million total positive-pair updates are rejected. A decreasing learning-rate schedule and separate random streams make repeated settings and seeds reproducible.

The output shows actual context pairs, a fixed-sample training-loss curve, initial/learned neighbour lists, and cosine matrices using the same vocabulary and colour scale. The diagnostic uses the same positive pairs and noise draws at every epoch, including epoch zero, to track the training objective. The pretrained demonstration is available before any live model is trained.

Coordinate heatmaps, the word map, and training cosine matrices have a visible value readout below the figure. Hover or select a cell/word to update it. Keyboard users can focus the current item and move with arrow keys. Inspection is local to the figure and does not dispatch a Pluto input event or retrain a model. The figures do not rely on browser-native SVG title tooltips.
