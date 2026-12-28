from moment_miner.embeddings.base import from_cache_or_hub


def test_the_hub_is_asked_only_for_a_model_that_is_not_here():
    asked = []

    def load(here):
        def from_pretrained(local_files_only):
            asked.append("cache" if local_files_only else "hub")
            if local_files_only and not here:
                raise OSError("not in the cache")
            return "model"
        return from_pretrained

    assert from_cache_or_hub(load(here=True)) == "model" and asked == ["cache"]
    assert from_cache_or_hub(load(here=False)) == "model" and asked[1:] == ["cache", "hub"]
