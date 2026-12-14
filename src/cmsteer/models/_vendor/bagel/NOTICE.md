# Vendored BAGEL inference code

The inference subset of BAGEL (ByteDance Seed, https://github.com/ByteDance-Seed/Bagel), released under the Apache
License 2.0 (`LICENSE`). Vendored so the model loads without a separate checkout; the changes are that imports
point at this package (`cmsteer.models._vendor.bagel`), and that `Bagel._forward_flow` accepts
`cfg_renorm_type="global_per_image"` (BAGEL's "global" guidance renorm computed per image, so images generated in a
batch match images generated one at a time).
