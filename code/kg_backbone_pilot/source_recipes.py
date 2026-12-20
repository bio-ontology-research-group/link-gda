"""Fixed source-informed recipes from LMPNN-linked LibKGE configurations."""
from copy import deepcopy


def init(method, **arguments):
    return {'method': method, 'args': arguments}


def recipes():
    common = {'reviewed': True, 'sampling': {'distribution': 'uniform', 'replacement': True, 'filtered': False, 'shared': False},
              'negative_score_chunk': 16384, 'loss_offset': 0., 'negative_samples': [0, 0, 0], 'sampled_loss': 'kl',
              'regularization_mode': 'batch_occurrence', 'regularization_weight': 1., 'normalize_rotate_phases': False}
    values = {
        'rescal': {'optimizer': 'Adam', 'learning_rate': .0007391873099551063, 'batch_size': 512, 'objective': 'source-one-vs-all',
                   'regularizer': 'none', 'regularization_weight': 0.,
                   'backbone_overrides': {'initialization': {'entity': init('normal_', mean=0., std=.12253330829253249),
                                                           'relation': init('normal_', mean=0., std=.12253330829253249)},
                                          'entity_dropout': .4267429455561116, 'relation_dropout': .15935746704923415}},
        'transe': {'optimizer': 'Adam', 'learning_rate': .00030000000000000014, 'batch_size': 128, 'objective': 'source-negative-sampling',
                   'negative_samples': [61, 0, 192], 'regularizer': 'none', 'regularization_weight': 0.,
                   'backbone_overrides': {'margin': 0., 'distance_p': 2,
                                          'initialization': {'entity': init('uniform_', a=-1.0000000000065512e-5, b=1.),
                                                             'relation': init('uniform_', a=-1.0000000000065512e-5, b=1.)},
                                          'entity_dropout': 0., 'relation_dropout': 0.}},
        'distmult': {'optimizer': 'Adagrad', 'learning_rate': .15953749294870845, 'batch_size': 1024, 'objective': 'source-negative-sampling',
                    'negative_samples': [255, 0, 402], 'regularizer': 'n3',
                    'factor_regularization_weights': {'entity': 2.816637953889144e-9 / 3, 'relation': 8.19925611568694e-15 / 3},
                    'backbone_overrides': {'initialization': {'entity': init('uniform_', a=-.9352212163936202, b=1.),
                                                             'relation': init('uniform_', a=-.9352212163936202, b=1.)},
                                          'entity_dropout': .4196834675552332, 'relation_dropout': .40971036404279193}},
        'conve': {'optimizer': 'Adagrad', 'learning_rate': .004276645525573683, 'batch_size': 1024, 'objective': 'source-one-vs-all',
                 'regularizer': 'n3', 'factor_regularization_weights': {'entity': 8.605027799155396e-15 / 3, 'relation': 2.231687936571624e-14 / 3},
                 'backbone_overrides': {'initialization': {'entity': init('xavier_normal_', gain=1.), 'relation': init('xavier_normal_', gain=1.)},
                                        'entity_dropout': 0., 'relation_dropout': .11757230155305998,
                                        'conve_dropout': [0., .5, .48769345636955713]}},
        'rotate': {'optimizer': 'Adagrad', 'learning_rate': .22032075441824278, 'batch_size': 128, 'objective': 'source-negative-sampling',
                  'negative_samples': [25, 0, 292], 'sampled_loss': 'bce', 'loss_offset': 10.552413063123822,
                  'regularizer': 'l2', 'regularization_mode': 'whole_table', 'normalize_rotate_phases': True,
                  'factor_regularization_weights': {'entity': 1.0112561331264489e-6 / 2, 'relation': 9.896801914862831e-18 / 2},
                  'backbone_overrides': {'margin': 0., 'distance_p': 2,
                                         'initialization': {'entity': init('xavier_normal_', gain=1.),
                                                            'relation': init('uniform_', a=-3.14159265359, b=3.14159265359)},
                                         'entity_dropout': 0., 'relation_dropout': 0.}}}
    return {name: {**deepcopy(common), **value, 'provenance': 'LMPNN-linked LibKGE fixed recipe; width800, frozen graph and query architecture adaptations; no HPO'} for name, value in values.items()}
