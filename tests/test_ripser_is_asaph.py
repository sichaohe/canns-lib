"""The persistence of this package is asaph's, under the name it always had."""

import asaph

from canns_lib.ripser import ripser


def test_ripser_is_the_asaph_function():
    assert ripser is asaph.ripser
