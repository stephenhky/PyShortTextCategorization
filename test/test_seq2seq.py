import io
import warnings

import numpy as np
import pytest

import shorttext
from shorttext.classifiers.bow.maxent.MaxEntClassification import logistic_framework
from shorttext.classifiers.embed.nnlib.frameworks import (
    CLSTMWordEmbed,
    CNNWordEmbed,
    DoubleCNNWordEmbed,
)
from shorttext.classifiers.embed.sumvec.frameworks import DenseWordEmbed
from shorttext.generators.seq2seq.charbaseS2S import (
    CharBasedSeq2SeqGenerator,
    charbases2s_suffices,
)
from shorttext.generators.seq2seq.s2skeras import (
    Seq2SeqWithKeras,
    kerasseq2seq_suffices,
)
from shorttext.smartload import smartload_compact_model


pytestmark = [
    pytest.mark.slow,
    pytest.mark.integration,
    pytest.mark.usefixtures("require_keras_backend"),
]


def test_sequential_frameworks_no_input_shape_warning():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        CNNWordEmbed(nb_labels=3, nb_filters=8, maxlen=6, vecsize=4)
        DoubleCNNWordEmbed(
            nb_labels=3, nb_filters_1=8, nb_filters_2=4, n_gram=2, filter_length_2=2, maxlen=6, vecsize=4
        )
        CLSTMWordEmbed(nb_labels=3, nb_filters=8, nb_rnnoutdim=8, maxlen=6, vecsize=4)
        DenseWordEmbed(nb_labels=3, vecsize=4)
        DenseWordEmbed(nb_labels=3, dense_nb_nodes=[8], dense_actfcn=["relu"], vecsize=4)
        logistic_framework(nb_features=10, nb_outputs=3)

    input_shape_warnings = [
        w for w in caught
        if issubclass(w.category, UserWarning) and "input_shape" in str(w.message)
    ]
    assert input_shape_warnings == []


def test_seq2seq_with_keras_suffices_and_roundtrip(tmp_path):
    vecsize = 5
    latent_dim = 8
    rng = np.random.default_rng(0)
    enc_in = rng.random((4, 3, vecsize), dtype=np.float32)
    dec_in = rng.random((4, 3, vecsize), dtype=np.float32)
    dec_out = np.zeros((4, 3, vecsize), dtype=np.float32)
    dec_out[:, :, 0] = 1.0

    s2s = Seq2SeqWithKeras(vecsize=vecsize, latent_dim=latent_dim)
    s2s.prepare_model()
    s2s.compile()
    s2s.fit(enc_in, dec_in, dec_out, batch_size=2, epochs=1)

    prefix = str(tmp_path / "s2s_noncompact")
    s2s.savemodel(prefix)
    for suffix in kerasseq2seq_suffices:
        assert (tmp_path / f"s2s_noncompact{suffix}").exists(), f"Missing {suffix}"

    s2s_loaded = Seq2SeqWithKeras.from_pretrained(prefix, compact=False)
    orig_states = s2s.encoder_model.predict(enc_in[:1])
    loaded_states = s2s_loaded.encoder_model.predict(enc_in[:1])
    for orig_s, load_s in zip(orig_states, loaded_states):
        np.testing.assert_allclose(orig_s, load_s, atol=1e-5)

    compact_path = tmp_path / "s2s_compact.bin"
    s2s.save_compact_model(str(compact_path))
    s2s_compact = smartload_compact_model(str(compact_path), None)
    compact_states = s2s_compact.encoder_model.predict(enc_in[:1])
    for orig_s, comp_s in zip(orig_states, compact_states):
        np.testing.assert_allclose(orig_s, comp_s, atol=1e-5)


def test_charbased_seq2seq_suffices_and_roundtrip(big_text, tmp_path):
    encoder = shorttext.generators.SentenceToCharVecEncoder.from_pretrained(
        io.StringIO(big_text)
    )
    sample_lines = big_text.splitlines()[:4]
    seq2seqer = CharBasedSeq2SeqGenerator(encoder, latent_dim=8, maxlen=20)
    seq2seqer.train(sample_lines, batch_size=2, epochs=1)

    prefix = str(tmp_path / "char_s2s")
    seq2seqer.savemodel(prefix)
    for suffix in charbases2s_suffices:
        assert (tmp_path / f"char_s2s{suffix}").exists(), f"Missing {suffix}"

    compact_path = tmp_path / "char_s2s.bin"
    seq2seqer.save_compact_model(str(compact_path))
    seq2seqer2 = smartload_compact_model(str(compact_path), None)

    decoded1 = seq2seqer.decode("apple", stochastic=False)
    decoded2 = seq2seqer2.decode("apple", stochastic=False)
    assert decoded1 == decoded2

    # Ensure resumed training on a reloaded generator compiles and runs cleanly
    seq2seqer2.train(sample_lines, batch_size=2, epochs=1)
