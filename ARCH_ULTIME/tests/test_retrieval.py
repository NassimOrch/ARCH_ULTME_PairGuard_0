from arch_ultime.retrieval import GroundedRetriever, normalized_source_digest, tokenize


def test_tokenizer_accent_and_hyphen():
    toks=tokenize('Attention-Revers, CRC et résonance!')
    assert 'attention-revers' in toks
    assert 'crc' in toks
    assert 'résonance' in toks


def test_bm25_ranks_relevant_source_and_keeps_provenance():
    docs=[
        {'text':'Le champ CRC est normalisé avec une somme des poids contrôlée.', 'source_id':'s1','source_path':'a.md','section':'CRC','text_sha256':'a'},
        {'text':'La méthode LoRA ajoute une mise à jour de faible rang aux poids.', 'source_id':'s2','source_path':'b.md','section':'LoRA','text_sha256':'b'},
    ]
    r=GroundedRetriever(docs).search('normalisation du champ CRC',top_k=2)
    assert r[0]['source_id']=='s1'
    assert r[0]['answer_type']=='verbatim_source_excerpt'
    assert r[0]['text_sha256']=='a'


def test_empty_and_unknown_query():
    r=GroundedRetriever([{'text':'contenu de test'}])
    assert r.search('   ')==[]
    assert r.search('motintrouvable')==[]


def test_source_digest_matches_corpus_normalization_contract():
    text = "  ARCH\u00a0  CordeDLia\n\tCRC  "
    normalized = "arch cordedlia crc"
    import hashlib
    expected = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    assert normalized_source_digest(text) == expected
