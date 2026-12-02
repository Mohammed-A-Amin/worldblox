"""Compile the same city with only the new basket geometry disabled."""
from worldblox import build, mapdata

original_prop = mapdata._prop


def omit_baskets(feature, *args, **kwargs):
    if feature.kind == "waste_basket":
        return []
    return original_prop(feature, *args, **kwargs)


if __name__ == "__main__":
    mapdata._prop = omit_baskets
    build.main()
