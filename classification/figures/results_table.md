| run | model | aug | loss | size | epochs_run | threshold | mAP_macro | mAP_micro | micro_P | micro_R | micro_F1 | macro_P | macro_R | macro_F1 | best_val_mAP | params_M | test_img_per_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| resnet50_strong_384 | resnet50 | strong | bce | 384 | 30 | 0.35 | 0.433 | 0.636 | 0.661 | 0.559 | 0.606 | 0.499 | 0.37 | 0.407 | 0.497 | 23.719 | 340.094 |
| efficientnet_b0_strong_384 | efficientnet_b0 | strong | bce | 384 | 30 | 0.3 | 0.414 | 0.653 | 0.63 | 0.589 | 0.609 | 0.442 | 0.368 | 0.39 | 0.498 | 4.139 | 350.58 |
| resnet50_strong_full | resnet50 | strong | bce | 224 | 30 | 0.2 | 0.409 | 0.612 | 0.602 | 0.558 | 0.579 | 0.474 | 0.371 | 0.399 | 0.462 | 23.719 | 526.863 |
| resnet50 | resnet50 | basic | bce | 224 | 15 | 0.3 | 0.4 | 0.612 | 0.645 | 0.536 | 0.586 | 0.483 | 0.336 | 0.38 | 0.471 | 23.719 | 562.82 |
| efficientnet_b0_strong_full | efficientnet_b0 | strong | bce | 224 | 30 | 0.45 | 0.387 | 0.605 | 0.679 | 0.479 | 0.562 | 0.485 | 0.275 | 0.328 | 0.463 | 4.139 | 510.948 |
| resnet50_strong_asl_full | resnet50 | strong | asl | 224 | 30 | 0.65 | 0.384 | 0.59 | 0.621 | 0.518 | 0.565 | 0.469 | 0.331 | 0.368 | 0.443 | 23.719 | 503.954 |
| efficientnet_b0_strong_asl_full | efficientnet_b0 | strong | asl | 224 | 30 | 0.65 | 0.37 | 0.601 | 0.608 | 0.527 | 0.565 | 0.434 | 0.312 | 0.342 | 0.456 | 4.139 | 527.749 |
| efficientnet_b0 | efficientnet_b0 | basic | bce | 224 | 16 | 0.4 | 0.36 | 0.575 | 0.646 | 0.479 | 0.55 | 0.423 | 0.261 | 0.305 | 0.422 | 4.139 | 497.966 |
