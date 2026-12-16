"""Open the offline interactive app (app/order_routing_sim.html) in your default browser."""
import pathlib
import webbrowser

page = pathlib.Path(__file__).resolve().parent / "app" / "order_routing_sim.html"
print(f"Opening {page}")
webbrowser.open(page.as_uri())
