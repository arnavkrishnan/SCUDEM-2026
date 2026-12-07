"""Run the tests and regenerate every figure and results table."""

import calibrate
import design
import fig_growth
import fig_mechanics
import forecast
import girth
import lifetime
import lifetime_check
import msk
import optimal_lift
import schedule
import sensitivity
import tests

if __name__ == "__main__":
    tests.run()
    fig_growth.main()
    fig_mechanics.main()
    lifetime.main()
    msk.main()
    optimal_lift.main()
    schedule.main()
    sensitivity.main()
    girth.main()  # writes results/girth.csv, used by the calibration steps below
    lifetime_check.main()
    calibrate.main()
    design.main()
    forecast.main()
