# FastAPI basics

FastAPI is a Python web framework for building APIs. It validates requests with Pydantic models and generates interactive OpenAPI documentation at the /docs path.

## Dependencies and testing

Dependency injection with Depends shares things such as database sessions between routes. Test an app without starting a server by using TestClient, which calls the routes in memory.

## Errors

Raise HTTPException with a status code to return an error response. A request that fails validation automatically returns status 422.
