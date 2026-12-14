import pandas as pd

from src.data.preprocess import (
    clean_plot,
    genre_list,
    iqr_fences,
    main_genre,
    normalize_wiki_url,
    origin_group,
    preprocess,
)

def test_clean_plot_removes_citations_urls_and_extra_spaces():
    text = "A man [1] goes home.[citation needed]  See http://example.com\n\nThe end."
    assert clean_plot(text) == "A man goes home. See The end."

def test_preprocess_lowercases_and_drops_stopwords_and_short_words():
    assert preprocess("The Film tells how a DOG saved Café owners!") == "dog saved cafe owners"

def test_genre_list_keeps_listed_order():
    assert genre_list("drama film, war film") == ["drama", "war"]
    assert genre_list("unknown") == []

def test_main_genre_picks_most_specific():
    assert main_genre("drama film, war film") == "war"
    assert main_genre("romantic comedy") == "romance"
    assert main_genre("") == "unknown"

def test_origin_group_maps_to_nine_classes():
    assert origin_group("Tamil") == "Bollywood"
    assert origin_group("South_Korean") == "Korean"
    assert origin_group("Cambodian") == "Khmer"
    assert origin_group("French") == "European"
    assert origin_group("Brazilian") == "Other"

def test_normalize_wiki_url_ignores_mobile_site_and_escaping():
    a = normalize_wiki_url("https://en.m.wikipedia.org/wiki/Ne_Zha_%282019_film%29")
    b = normalize_wiki_url("http://en.wikipedia.org/wiki/Ne_Zha_(2019_film)")
    assert a == b == "ne_zha_(2019_film)"

def test_iqr_fences():
    assert iqr_fences(pd.Series([1, 2, 3, 4, 5])) == (-1.0, 7.0)
