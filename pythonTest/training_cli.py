"""Common 1D Hamiltonian and model options for ED and VMC training."""

from NeuralNetworkClass import ARCH_BUILDERS


def parse_training_args(parser, *, hidden_dim, nmax):
    parser.add_argument("--arch", choices=ARCH_BUILDERS, default="FCNet")
    parser.add_argument("--L", type=int, default=4)
    parser.add_argument("--Ntot", type=int, help="particle count (default L)")
    parser.add_argument("--Nmax", type=int, default=nmax)
    parser.add_argument("--t", type=float, default=1.0)
    interaction = parser.add_mutually_exclusive_group()
    interaction.add_argument("--U-over-t", type=float,
                             help="physical U_model/t (default 3.275, unit-filling BKT reference)")
    interaction.add_argument("--U", type=float,
                             help="legacy coefficient of n(n-1), equal to U_model/2")
    parser.add_argument("--mu", type=float, default=0.0)
    parser.add_argument("--pbc", action="store_true", default=True)
    parser.add_argument("--no-pbc", dest="pbc", action="store_false")
    parser.add_argument("--hidden_dim", type=int,
                        help=f"hidden dimension (default {hidden_dim}, GJDihedralConv1D width 6)")
    args = parser.parse_args()
    if args.Ntot is None:
        args.Ntot = args.L
    if args.U is None:
        if args.t == 0:
            parser.error("U_model/t is undefined at t=0. Supply --U (U_model/2) instead.")
        if args.U_over_t is None:
            args.U_over_t = 3.275
        args.U = args.U_over_t * args.t / 2
    elif args.t != 0:
        args.U_over_t = 2 * args.U / args.t
    print(f"U_model/t = {args.U_over_t if args.t else 'undefined'} (t = {args.t})")
    if args.hidden_dim is None:
        args.hidden_dim = 6 if args.arch == "GJDihedralConv1D" else hidden_dim
    return args
