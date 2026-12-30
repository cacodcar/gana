"""Compare orders before and after an afternoon price cut."""

from gana import I, P, Prg, V, inf, sigma
from gana.plotting import grid, interactive

capacity = 4
required = 9
p = Prg("orders")
p.period = I("morning", "afternoon", "evening")
p.price = P(p.period, _=[2, 5, 3])
p.order = V(p.period)
p.available = p.order <= capacity
p.required = sigma(p.order) == required
p.bill = inf(sigma(p.price * p.order) + 1)
p.opt()


# Capture the first order
def orders(solution):
    """Keep the same scale for each delivery schedule."""
    return p.order.bar(
        n_sol=solution,
        label="Order",
        xlabel="Period",
        ylabel="Units",
        ylim=(0, 5),
        legend=False,
        fig_size=(4.4, 2.8),
    )


before = orders(0)

# Change the afternoon price
p.price |= P(p.afternoon, _=1)
p.bill = inf(sigma(p.price * p.order) + 1)
p.opt()
after = orders(1)

# Compare the orders
view = interactive(
    {"Before": before, "After": after},
    selector="Price change",
    compare=True,
)

# Export both formats
view.save("orders.html")
pair = [before.with_options(title="Before"), after.with_options(title="After")]
grid(pair, sharey=True).save("orders.png", fig_size=(8, 3.2))
